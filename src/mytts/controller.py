"""Application state shared by the windows: voices, speech, phrases, audio output and the hotkey.

Everything here runs on the GUI thread. Model work runs on TtsService's worker thread and audio
on the Player's thread; their callbacks arrive here as queued Qt signals.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import QApplication

from . import paths, win32
from .audio_output import OutputDevice, Player, find_device, list_output_devices
from .engine import TtsEngine
from .hotkey import GlobalHotkeys, Hotkey, hotkey_problem, parse_hotkey
from .phrases import Phrase, PhraseCache, PhraseStore
from .service import TtsService
from .settings import (
    DEFAULT_HOTKEY,
    MAX_STYLE_SHORTCUTS,
    SPEED_MAX,
    SPEED_MIN,
    VOLUME_MAX,
    VOLUME_MIN,
    Settings,
)
from .styles import normalize_instruct, style_label, supports_style
from .voices import VoiceFolderError, VoiceInfo, VoiceLibrary

log = logging.getLogger(__name__)

MINI_BAR_HOTKEY_ID = 1
_SAVE_DELAY_MS = 600
_QUEUED = Qt.ConnectionType.QueuedConnection


def _same_voice(a: VoiceInfo | None, b: VoiceInfo | None) -> bool:
    if a is None or b is None:
        return a is b
    return a.id == b.id and a.fingerprint == b.fingerprint


class AppController(QObject):
    voices_changed = Signal()
    # "no_voice" | "loading" | "ready" | "error", detail text
    voice_state_changed = Signal(str, str)
    # speech queued, being generated, or audio playing
    speaking_changed = Signal(bool)
    activity_changed = Signal()
    phrases_changed = Signal()
    phrase_ready_changed = Signal(str)
    devices_changed = Signal()
    hotkey_changed = Signal()
    # the typed-text style changed, or whether the current voice accepts styles
    style_changed = Signal()
    # the style shortcut keys or their styles changed
    style_shortcuts_changed = Signal()
    # text, is_error
    message = Signal(str, bool)
    # audio seconds, generation seconds
    stats_changed = Signal(float, float)
    mini_bar_toggle_requested = Signal()

    # Raised on the audio and worker threads, delivered on the GUI thread.
    _player_playing = Signal(bool)
    _player_error = Signal(str)
    _voice_removed = Signal(str, str)

    def __init__(self, app: QApplication) -> None:
        super().__init__()
        paths.ensure_dirs()
        self._settings_path = paths.settings_file()
        self.settings = Settings.load(self._settings_path)
        self.library = VoiceLibrary(paths.user_voices_dir(), paths.bundled_voices_dir())
        self._phrases = PhraseStore(paths.phrases_file())
        self._cache = PhraseCache(paths.cache_dir() / "phrases")
        self._player = Player(on_playing_changed=self._player_playing.emit, on_error=self._player_error.emit)
        self._engine = TtsEngine()
        self._service = TtsService(self._engine, self._player, self._cache)
        self._hotkeys = GlobalHotkeys(app)

        self.voices: list[VoiceInfo] = []
        self.voice_problems: list[tuple[Path, str]] = []
        self.voice_state = "no_voice"
        self.voice_detail = ""
        self.devices: list[OutputDevice] = []
        self.current_device: OutputDevice | None = None
        self.hotkey_error: str | None = None
        self.last_stats: tuple[float, float] | None = None
        self._busy = False
        self._playing = False
        self._speaking = False
        self._hotkeys_suspended = False
        self._started = False
        self._shut_down = False

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(_SAVE_DELAY_MS)
        self._save_timer.timeout.connect(self._save_settings_now)

        self._player_playing.connect(self._on_playing_changed, _QUEUED)
        self._player_error.connect(self._on_player_error, _QUEUED)
        self._voice_removed.connect(self._on_voice_removed, _QUEUED)
        self._service.state_changed.connect(self._on_state_changed, _QUEUED)
        self._service.busy_changed.connect(self._on_busy_changed, _QUEUED)
        self._service.error.connect(self._on_service_error, _QUEUED)
        self._service.phrase_cached.connect(self._on_phrase_cached, _QUEUED)
        self._service.stats.connect(self._on_stats, _QUEUED)
        self._hotkeys.activated.connect(self._on_hotkey)

    # ---- lifecycle -------------------------------------------------------------------------

    def start(self) -> None:
        """Find devices and voices, register the hotkey and load the last voice."""
        if self._started:
            return
        self._started = True
        self._player.set_volume(self.settings.volume)
        self._player.set_speed(self.settings.speech_speed)
        self._load_devices(rescan_backend=False)
        self.apply_hotkey()
        self.rescan_voices(select=self.settings.voice_id)

    def shutdown(self) -> None:
        if self._shut_down:
            return
        self._shut_down = True
        self._hotkeys.unregister_all()
        self._save_settings_now()
        self._service.shutdown()
        self._player.close()

    # ---- state -----------------------------------------------------------------------------

    @property
    def current_voice(self) -> VoiceInfo | None:
        return self._service.target_voice

    @property
    def busy(self) -> bool:
        """Speech is queued or being generated."""
        return self._busy

    @property
    def playing(self) -> bool:
        return self._playing

    @property
    def speaking(self) -> bool:
        return self._busy or self._playing

    @property
    def style_supported(self) -> bool:
        voice = self.current_voice
        return voice is not None and supports_style(voice.model_size)

    # ---- voices ----------------------------------------------------------------------------

    def rescan_voices(self, select: str | None = None) -> None:
        """Re-read the voice folders and keep the active voice, or pick one."""
        self.voices, self.voice_problems = self.library.scan()
        if self.voice_problems:
            folder, reason = self.voice_problems[0]
            more = f" 외 {len(self.voice_problems) - 1}개" if len(self.voice_problems) > 1 else ""
            self._notify(f"쓸 수 없는 음성 폴더가 있어요: {folder.name}{more} — {reason}", error=True)
        current = self.current_voice
        wanted = select if select is not None else (current.id if current else None)
        voice = self._find_voice(wanted) or (self.voices[0] if self.voices else None)
        self._activate(voice)
        self.voices_changed.emit()

    def select_voice(self, voice_id: str) -> None:
        voice = self._find_voice(voice_id)
        if voice is not None:
            self._activate(voice)

    def reload_voice(self) -> None:
        voice = self.current_voice
        if voice is not None:
            self._activate(voice, force=True)

    def voice_imported(self, voice: VoiceInfo) -> None:
        self._notify(f"음성을 추가했어요: {voice.name}")
        self.rescan_voices(select=voice.id)

    def rename_voice(self, voice: VoiceInfo, new_name: str) -> str | None:
        """Rename an imported voice. Returns an error message, or None on success."""
        name = new_name.strip()
        if not name:
            return "이름을 입력해 주세요."
        try:
            self.library.rename(voice, name)
        except (VoiceFolderError, OSError) as exc:
            return str(exc)
        self.rescan_voices()
        return None

    def remove_voice(self, voice: VoiceInfo) -> None:
        """Move an imported voice to the Recycle Bin, unloading it first if it is in use."""
        if voice.bundled:
            self._notify("앱에 포함된 음성은 여기서 지울 수 없어요.", error=True)
            return
        if self.current_voice is not None and self.current_voice.id == voice.id:
            self._service.load_voice(None)
            self.style_changed.emit()
        engine, library, cache, done = self._engine, self.library, self._cache, self._voice_removed

        def remove() -> None:
            # Runs on the TTS worker after the unload queued above, so the model no longer uses
            # the files. Speech still queued for another voice does not touch them.
            try:
                if engine.voice is not None and engine.voice.id == voice.id:
                    engine.unload()
                library.remove(voice, win32.move_to_recycle_bin)
            except (VoiceFolderError, OSError) as exc:
                done.emit(voice.id, str(exc))
                return
            cache.clear_voice(voice.fingerprint)
            done.emit(voice.id, "")

        self._service.submit(remove)

    def _find_voice(self, voice_id: str | None) -> VoiceInfo | None:
        if not voice_id:
            return None
        return next((voice for voice in self.voices if voice.id == voice_id), None)

    def _activate(self, voice: VoiceInfo | None, force: bool = False) -> None:
        current = self.current_voice
        if _same_voice(voice, current) and (voice is None or (not force and self.voice_state != "error")):
            if voice is not None and voice != current:
                self._service.refresh_target(voice)  # renamed: same model, new details
            return
        self._service.load_voice(voice)
        if voice is not None and self.settings.voice_id != voice.id:
            self.settings.voice_id = voice.id
            self._schedule_save()
        self.style_changed.emit()

    # ---- speech ----------------------------------------------------------------------------

    def speak(self, text: str) -> bool:
        """Speak typed text in the chosen style. Returns False (and says why) when refused."""
        text = text.strip()
        if not text or not self._voice_usable():
            return False
        style = self.settings.speech_style if self.style_supported else ""
        if not self._service.speak(text, style=style):
            return False
        if self.voice_state == "loading":
            self._notify("음성을 불러오는 중이에요. 준비되면 바로 말해요.")
        return True

    def stop(self) -> None:
        self._service.stop()

    def set_speech_style(self, instruct: str) -> None:
        instruct = normalize_instruct(instruct)
        if instruct == self.settings.speech_style:
            return
        self.settings.speech_style = instruct
        self._schedule_save()
        self.style_changed.emit()

    def style_shortcuts(self) -> list[tuple[str, str]]:
        """(key, style instruction) pairs, keys in Qt's portable text form such as "Ctrl+1"."""
        return [(entry["key"], entry["style"]) for entry in self.settings.style_shortcuts]

    def set_style_shortcuts(self, shortcuts: list[tuple[str, str]]) -> None:
        self.settings.style_shortcuts = [
            {"key": key.strip(), "style": normalize_instruct(style)}
            for key, style in shortcuts[:MAX_STYLE_SHORTCUTS]
            if key.strip()
        ]
        self._schedule_save()
        self.style_shortcuts_changed.emit()

    def switch_style(self, instruct: str) -> None:
        """A style shortcut was pressed: use `instruct` for typed text and say so."""
        if not self.style_supported:
            reason = "음성이 없어요" if self.current_voice is None else "지금 음성은 말투를 지원하지 않아요"
            self._notify(f"말투를 바꿀 수 없어요: {reason}. 말투는 1.7B 음성에서만 적용돼요.", error=True)
            return
        self.set_speech_style(instruct)
        self._notify(f"말투: {style_label(self.settings.speech_style)}")

    def set_speed(self, speed: float) -> None:
        speed = round(max(SPEED_MIN, min(SPEED_MAX, float(speed))), 2)
        self.settings.speech_speed = speed
        self._player.set_speed(speed)
        self._schedule_save()

    def _voice_usable(self) -> bool:
        if self.current_voice is None:
            self._notify("먼저 음성 폴더를 추가해 주세요.", error=True)
            return False
        if self.voice_state == "error":
            self._notify(f"음성을 쓸 수 없어요: {self.voice_detail}", error=True)
            return False
        return True

    # ---- phrases ---------------------------------------------------------------------------

    def phrase_list(self) -> list[Phrase]:
        return self._phrases.all()

    def is_phrase_ready(self, phrase: Phrase) -> bool:
        voice = self.current_voice
        return voice is not None and self._cache.has(
            voice.fingerprint, phrase.text, self._phrase_style(phrase)
        )

    def play_phrase(self, phrase_id: str) -> bool:
        phrase = self._phrases.get(phrase_id)
        voice = self.current_voice
        if phrase is None:
            return False
        if voice is None:
            self._notify("먼저 음성 폴더를 추가해 주세요.", error=True)
            return False
        style = self._phrase_style(phrase)
        # Stored audio still plays when the model failed to load.
        if self.voice_state == "error" and not self._cache.has(voice.fingerprint, phrase.text, style):
            self._notify(f"음성을 쓸 수 없어요: {self.voice_detail}", error=True)
            return False
        return self._service.speak(phrase.text, style=style, phrase_id=phrase.id, cache=True)

    def add_phrase(self, text: str, label: str = "", style: str = "") -> Phrase | None:
        if not text.strip():
            return None
        phrase = self._phrases.add(text, label, style)
        self.phrases_changed.emit()
        self._precache([phrase])
        return phrase

    def update_phrase(self, phrase_id: str, text: str, label: str, style: str) -> None:
        if not text.strip():
            return
        phrase = self._phrases.update(phrase_id, text, label, style)
        if phrase is None:
            return
        self.phrases_changed.emit()
        self._prune_phrase_cache()
        self._precache([phrase])

    def remove_phrase(self, phrase_id: str) -> None:
        self._phrases.remove(phrase_id)
        self.phrases_changed.emit()
        self._prune_phrase_cache()

    def move_phrase(self, phrase_id: str, offset: int) -> None:
        self._phrases.move(phrase_id, offset)
        self.phrases_changed.emit()

    def regenerate_phrase(self, phrase_id: str) -> None:
        """Throw away a phrase's stored audio and generate it again (the result varies per run)."""
        phrase = self._phrases.get(phrase_id)
        voice = self.current_voice
        if phrase is None or voice is None:
            return
        if self.voice_state not in ("ready", "loading"):
            self._notify("음성이 준비되지 않아 지금은 새로 만들 수 없어요.", error=True)
            return
        style = self._phrase_style(phrase)
        self._cache.discard(voice.fingerprint, phrase.text, style)
        self._emit_ready_changed(phrase.text, style)
        self._precache([phrase])
        self._notify(f"'{phrase.display}' 음성을 새로 만들고 있어요.")

    def _phrase_style(self, phrase: Phrase) -> str:
        return phrase.style if self.style_supported else ""

    def _precache(self, phrases: list[Phrase]) -> None:
        if self.current_voice is None or self.voice_state == "error":
            return
        self._service.precache([(p.id, p.text, self._phrase_style(p)) for p in phrases])

    def _prune_phrase_cache(self) -> None:
        voice = self.current_voice
        if voice is not None:
            self._cache.prune(
                voice.fingerprint, [(p.text, self._phrase_style(p)) for p in self._phrases.all()]
            )

    # ---- audio output ----------------------------------------------------------------------

    def refresh_devices(self) -> None:
        """Look for audio devices again (after plugging in a headset or installing VB-CABLE)."""
        self._load_devices(rescan_backend=True)

    def select_device(self, device: OutputDevice | None) -> None:
        """None follows the Windows default output device."""
        self.current_device = device
        self.settings.output_device_name = device.name if device else None
        self.settings.output_device_hostapi = device.hostapi if device else None
        self._player.set_device(device)
        self._schedule_save()

    def set_volume(self, percent: int) -> None:
        percent = max(VOLUME_MIN, min(VOLUME_MAX, int(percent)))
        self.settings.volume = percent
        self._player.set_volume(percent)
        self._schedule_save()

    def _load_devices(self, rescan_backend: bool) -> None:
        try:
            if rescan_backend:
                self._player.refresh_devices()
            self.devices = list_output_devices()
        except Exception as exc:  # noqa: BLE001 - PortAudio errors vary by driver
            log.exception("Could not list output devices")
            self.devices = []
            self._notify(f"출력 장치 목록을 읽지 못했어요: {exc}", error=True)
        name = self.settings.output_device_name
        device = find_device(self.devices, name, self.settings.output_device_hostapi)
        if name and device is None:
            self._notify(f"저장한 출력 장치를 찾지 못해 Windows 기본 장치로 재생해요: {name}", error=True)
        self.current_device = device
        self._player.set_device(device)
        self.devices_changed.emit()

    # ---- hotkey and window options ---------------------------------------------------------

    def apply_hotkey(self) -> None:
        """Register the mini-bar hotkey from the settings (or release it when turned off)."""
        self._hotkeys.unregister(MINI_BAR_HOTKEY_ID)
        self.hotkey_error = None
        if self.settings.hotkey_enabled and not self._hotkeys_suspended:
            self.hotkey_error = self._hotkeys.register(MINI_BAR_HOTKEY_ID, self._configured_hotkey())
            if self.hotkey_error:
                self._notify(self.hotkey_error, error=True)
        self.hotkey_changed.emit()

    def set_hotkey_enabled(self, enabled: bool) -> None:
        if self.settings.hotkey_enabled == enabled:
            return
        self.settings.hotkey_enabled = enabled
        self._schedule_save()
        self.apply_hotkey()

    def set_hotkey(self, hotkey: Hotkey) -> str | None:
        """Use `hotkey` for the mini bar. On failure the old one stays and the reason is returned."""
        problem = hotkey_problem(hotkey)
        if problem:
            # Put the old hotkey back now, so the refresh this causes comes before the caller
            # shows the returned message (a later resume_hotkeys() is then a no-op).
            self.resume_hotkeys()
            return problem
        previous = self.settings.hotkey
        self.settings.hotkey = str(hotkey)
        self._hotkeys_suspended = False
        if self.settings.hotkey_enabled:
            self._hotkeys.unregister(MINI_BAR_HOTKEY_ID)
            error = self._hotkeys.register(MINI_BAR_HOTKEY_ID, hotkey)
            if error:
                self.settings.hotkey = previous
                self.apply_hotkey()
                return error
        self.hotkey_error = None
        self._schedule_save()
        self.hotkey_changed.emit()
        return None

    def suspend_hotkeys(self) -> None:
        """Release the global hotkey while a new one is being recorded."""
        self._hotkeys_suspended = True
        self._hotkeys.unregister(MINI_BAR_HOTKEY_ID)

    def resume_hotkeys(self) -> None:
        if self._hotkeys_suspended:
            self._hotkeys_suspended = False
            self.apply_hotkey()

    def set_always_on_top(self, on_top: bool) -> None:
        self.settings.always_on_top = on_top
        self._schedule_save()

    def set_mini_bar_hide_after_send(self, hide: bool) -> None:
        self.settings.mini_bar_hide_after_send = hide
        self._schedule_save()

    def set_mini_bar_pos(self, x: int, y: int) -> None:
        self.settings.mini_bar_pos = [int(x), int(y)]
        self._schedule_save()

    def set_mini_bar_hangul(self, hangul: bool) -> None:
        if self.settings.mini_bar_hangul != hangul:
            self.settings.mini_bar_hangul = hangul
            self._schedule_save()

    def set_main_geometry(self, geometry: str) -> None:
        self.settings.main_geometry = geometry
        self._schedule_save()

    def _configured_hotkey(self) -> Hotkey:
        try:
            return parse_hotkey(self.settings.hotkey)
        except ValueError:
            log.warning("Invalid saved hotkey %r; using the default", self.settings.hotkey)
            self.settings.hotkey = DEFAULT_HOTKEY
            self._schedule_save()
            return parse_hotkey(DEFAULT_HOTKEY)

    # ---- callbacks -------------------------------------------------------------------------

    @Slot(str, str)
    def _on_state_changed(self, state: str, detail: str) -> None:
        self.voice_state = state
        self.voice_detail = detail
        if state == "error":
            self._notify(detail, error=True)
        self.voice_state_changed.emit(state, detail)
        if state == "ready":
            self._prune_phrase_cache()
            self._precache(self._phrases.all())

    @Slot(bool)
    def _on_busy_changed(self, _busy: bool) -> None:
        # Read the live value: signals from the GUI and worker threads may arrive out of order.
        self._busy = self._service.busy
        self._update_speaking()

    @Slot(bool)
    def _on_playing_changed(self, playing: bool) -> None:
        self._playing = playing
        self._update_speaking()

    def _update_speaking(self) -> None:
        self.activity_changed.emit()
        speaking = self._busy or self._playing
        if speaking != self._speaking:
            self._speaking = speaking
            self.speaking_changed.emit(speaking)

    @Slot(str)
    def _on_service_error(self, text: str) -> None:
        self._notify(text, error=True)

    @Slot(str)
    def _on_player_error(self, text: str) -> None:
        self._notify(text, error=True)

    @Slot(str)
    def _on_phrase_cached(self, phrase_id: str) -> None:
        phrase = self._phrases.get(phrase_id)
        if phrase is None:
            return
        # Phrases with the same text and style share one stored clip.
        self._emit_ready_changed(phrase.text, self._phrase_style(phrase))

    def _emit_ready_changed(self, text: str, style: str) -> None:
        for phrase in self._phrases.all():
            if phrase.text == text and self._phrase_style(phrase) == style:
                self.phrase_ready_changed.emit(phrase.id)

    @Slot(float, float)
    def _on_stats(self, audio_seconds: float, generation_seconds: float) -> None:
        self.last_stats = (audio_seconds, generation_seconds)
        self.stats_changed.emit(audio_seconds, generation_seconds)

    @Slot(str, str)
    def _on_voice_removed(self, _voice_id: str, error: str) -> None:
        if error:
            self._notify(f"음성을 지우지 못했어요: {error}", error=True)
        else:
            self._notify("음성을 휴지통으로 옮겼어요.")
        self.rescan_voices()

    @Slot(int)
    def _on_hotkey(self, hotkey_id: int) -> None:
        if hotkey_id == MINI_BAR_HOTKEY_ID:
            self.mini_bar_toggle_requested.emit()

    # ---- helpers ---------------------------------------------------------------------------

    def _notify(self, text: str, error: bool = False) -> None:
        if error:
            log.warning("%s", text)
        else:
            log.info("%s", text)
        self.message.emit(text, error)

    def _schedule_save(self) -> None:
        self._save_timer.start()

    @Slot()
    def _save_settings_now(self) -> None:
        self._save_timer.stop()
        try:
            self.settings.save(self._settings_path)
        except OSError:
            log.exception("Could not save settings to %s", self._settings_path)
