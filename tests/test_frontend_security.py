import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "app" / "frontend" / "app.js"
INDEX_HTML = ROOT / "app" / "frontend" / "index.html"


def test_frontend_has_no_unescaped_innerhtml_sinks():
    js = APP_JS.read_text(encoding="utf-8")

    assert "function escapeHtml(" in js
    assert 'replace(/"/g, "&quot;")' in js
    assert "replace(/'/g, \"&#39;\")" in js

    innerhtml_lines = [line.strip() for line in js.splitlines() if "innerHTML" in line]
    assert len(innerhtml_lines) == 2
    assert any(line.startswith("chatMessages.innerHTML = `") for line in innerhtml_lines)
    assert any(line == "bodyEl.innerHTML = formatMarkdown(text);" for line in innerhtml_lines)

    forbidden_patterns = [
        r"\$\{providerUsed\}",
        r"\$\{ihcTags\}",
        r"attachedFilesPreview\.innerHTML\s*=",
        r"insightList\.innerHTML\s*=",
        r"sampleStats\.innerHTML\s*=",
        r"probChart\.innerHTML\s*=",
        r"topGenes\.innerHTML\s*=",
        r"suppressedGenes\.innerHTML\s*=",
        r"row\.innerHTML\s*=",
    ]
    for pat in forbidden_patterns:
        assert not re.search(pat, js), f"Unsafe innerHTML pattern still present: {pat}"


def test_frontend_uses_session_storage_for_api_keys():
    js = APP_JS.read_text(encoding="utf-8")

    assert 'sessionStorage.setItem("detectai_ai_api_key"' in js or "sessionStorage.setItem(AI_API_KEY_SESSION_KEY" in js
    assert 'sessionStorage.getItem("detectai_ai_api_key"' in js or "sessionStorage.getItem(AI_API_KEY_SESSION_KEY" in js
    assert 'localStorage.setItem("detectai_ai_config", JSON.stringify(state.aiConfig))' not in js
    assert "delete parsed.api_key" in js
    assert 'providerName === "openai_compatible"' in js
    assert 'provider_name: "offline"' in js


def test_index_html_welcome_and_storage_copy():
    html = INDEX_HTML.read_text(encoding="utf-8")

    assert "**Predict**" not in html
    assert "<strong>Predict</strong>" in html
    assert "local storage" not in html.lower()
    assert "session storage" in html.lower()


def test_frontend_js_syntax_if_node_available():
    node = shutil.which("node")
    if node is None:
        return
    proc = subprocess.run([node, "--check", str(APP_JS)], capture_output=True, text=True)
    assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}"
