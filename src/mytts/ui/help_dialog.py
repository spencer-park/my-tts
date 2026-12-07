"""Help window: voice folders, sending audio to a stream, the mini bar, style and speed."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QPushButton, QTextBrowser, QVBoxLayout, QWidget

from .. import APP_NAME
from ..settings import DEFAULT_HOTKEY
from .theme import COLORS

_CSS = f"""
h3 {{ color: {COLORS["text"]}; font-size: 12pt; margin-top: 18px; margin-bottom: 6px; }}
p, li {{ color: {COLORS["text"]}; line-height: 140%; }}
li {{ margin-bottom: 5px; }}
a {{ color: {COLORS["accent"]}; }}
.muted {{ color: {COLORS["muted"]}; }}
.key {{ color: #ffffff; background-color: {COLORS["raised"]}; }}
"""

_HTML = f"""
<h3 style="margin-top: 0px;">음성 폴더</h3>
<ul>
<li>Colab에서 학습이 끝나면 결과 폴더 안에 <b>checkpoint-epoch-N</b> 폴더가 생겨요.
N이 가장 큰 폴더가 마지막까지 학습한 음성이에요.</li>
<li>음성 옆의 <b>추가</b> 버튼으로 그 폴더를 고르거나, 폴더를 메인 창에 끌어다 놓으세요.
상위 폴더를 골라도 안에서 찾아 줘요.</li>
<li>또는 MyTTS.exe 옆의 <b>voices</b> 폴더에 넣어 두면 앱을 켤 때 목록에 나와요.</li>
<li class="muted">필요한 파일: config.json, model.safetensors, generation_config.json, tokenizer_config.json,
vocab.json, merges.txt, speech_tokenizer 폴더(config.json, model.safetensors)</li>
</ul>

<h3>방송에 소리 보내기</h3>
<p>무료 가상 오디오 장치인 <a href="https://vb-audio.com/Cable/">VB-CABLE</a>을 쓰는 방법이 가장 확실해요.</p>
<ol>
<li>VB-CABLE을 설치하고 PC를 다시 시작해요.</li>
<li>MyTTS의 출력 장치를 <b>CABLE Input</b>으로 골라요. 목록에 없으면 ⟳ 버튼을 누르세요.</li>
<li>OBS에서 소스 추가 → <b>오디오 입력 캡처</b>를 만들고 장치를 <b>CABLE Output</b>으로 골라요.</li>
</ol>
<p class="muted">내 귀로도 들으려면 OBS의 오디오 고급 속성에서 이 소스의 모니터링을 켜세요.</p>
<p>VB-CABLE 없이 하려면 OBS에서 <b>애플리케이션 오디오 캡처</b> 소스를 추가하고 MyTTS를 고르세요.
이때 출력 장치는 평소 쓰는 스피커나 헤드셋 그대로 두면 돼요.</p>

<h3>미니 입력 바</h3>
<ul>
<li>단축키(기본 <span class="key">&nbsp;{DEFAULT_HOTKEY}&nbsp;</span>)를 누르면
게임이나 OBS 위에 작은 입력 창이 떠요. 한 번 더 누르면 닫혀요.
단축키 칸을 누른 뒤 새 조합을 누르면 바꿀 수 있어요.</li>
<li><span class="key">&nbsp;Enter&nbsp;</span> 말하기 · <span class="key">&nbsp;Esc&nbsp;</span> 닫기 ·
<span class="key">&nbsp;↑&nbsp;</span><span class="key">&nbsp;↓&nbsp;</span> 전에 보낸 문장 ·
<span class="key">&nbsp;Alt+1~9&nbsp;</span> 자주 쓰는 문장 바로 재생 ·
<span class="key">&nbsp;Ctrl+1~5&nbsp;</span> 말투 바꾸기</li>
<li><b>보낸 뒤 미니 바 숨기기</b>를 켜 두면 말한 뒤 바가 닫히고 하던 창으로 돌아가요.
바 바깥을 클릭해도 닫혀요.</li>
<li>바의 빈 곳을 끌어서 옮길 수 있어요. 옮긴 위치는 기억해요.</li>
<li>전체 화면(독점) 게임 위에는 바가 보이지 않을 수 있어요.
게임의 화면 모드를 <b>테두리 없는 창 모드</b>로 바꿔 주세요.</li>
</ul>

<h3>말투와 속도</h3>
<ul>
<li>속도는 모든 음성에 적용되고, 빠르기를 바꿔도 목소리 높이는 그대로예요.</li>
<li>말투는 1.7B 모델로 학습한 음성에서만 적용돼요.
학습한 음성은 말투를 약하게 따르거나 무시할 수도 있어요.</li>
<li>말투를 직접 입력할 때는 영어로 짧게 쓰면 더 잘 따라요.</li>
<li><span class="key">&nbsp;Ctrl+1~5&nbsp;</span>를 누르면 말투가 바로 바뀌어요
(기본 · 밝고 신나게 · 차분하게 · 슬프게 · 화난 듯이).
메인 창이나 미니 입력 바가 앞에 있을 때 동작해요.
말투 옆의 <b>단축키</b> 버튼에서 키와 말투를 바꾸거나 더할 수 있어요.</li>
</ul>

<h3>속도와 사양</h3>
<ul>
<li>CPU에서는 문장 하나를 만드는 데 몇 초 이상 걸려요. NVIDIA 그래픽카드용 버전은 훨씬 빨라요.</li>
<li>자주 쓰는 문장은 음성을 미리 만들어 두기 때문에 누르면 바로 재생돼요.
점선 버튼은 아직 음성이 준비되지 않은 문장이에요.</li>
<li>음성을 처음 불러올 때는 1~2분쯤 걸려요. 그동안 입력해 두면 준비되는 대로 말해요.</li>
</ul>
"""


class HelpDialog(QDialog):
    """Non-modal help window, so the main window stays usable while following the steps."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} 도움말")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(560, 600)

        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        document = browser.document()
        document.setDefaultStyleSheet(_CSS)
        document.setDocumentMargin(14)
        document.setIndentWidth(22)
        browser.setHtml(_HTML)

        close_button = QPushButton("닫기")
        close_button.setDefault(True)
        close_button.clicked.connect(self.close)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 12, 0)
        buttons.addStretch(1)
        buttons.addWidget(close_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 12)
        layout.setSpacing(10)
        layout.addWidget(browser, 1)
        layout.addLayout(buttons)


def show_help(parent: QWidget | None = None) -> None:
    """Show the help window, reusing the one already open for `parent`."""
    dialog = parent.findChild(HelpDialog) if parent is not None else None
    if dialog is None:
        dialog = HelpDialog(parent)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
