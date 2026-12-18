"""Make a single offline report with charts and annotated test frames."""

import base64
import re
from pathlib import Path

import markdown

STYLE = """
*{box-sizing:border-box}
body{margin:0;color:#1c344b;background:#f1f5f8;font:17px/1.58 system-ui,sans-serif}
article{max-width:1220px;margin:auto;background:white;padding:38px 5% 72px}
header{color:#007469;font-weight:700;letter-spacing:1.6px;font-size:13px}
h1,h2,h3{line-height:1.2;text-wrap:balance;color:#142e46}
h1{font-size:clamp(30px,4vw,47px);margin:18px 0 30px}
h2{border-top:1px solid #d5e0e7;padding-top:30px;margin:42px 0 16px}
h3{margin:27px 0 8px;font-size:19px}
p{max-width:90ch;margin:12px 0}
a{color:#006d65;text-underline-offset:3px}
nav{display:flex;flex-wrap:wrap;gap:8px 20px;font-size:14px;margin-top:12px}
h1+p{font-size:19px;border-left:4px solid #008276;padding:10px 20px;background:#eff8f6}
img{max-width:100%;height:auto;display:block;margin:auto}
figure{margin:16px 0 32px;border:1px solid #dce5eb;border-radius:8px;overflow:auto}
.scroll{overflow:auto;margin:22px 0}
table{width:100%;border-collapse:collapse;font-size:15px;font-variant-numeric:tabular-nums}
th{background:#193952;color:white;text-align:left;white-space:nowrap}
td,th{padding:9px 10px;border-bottom:1px solid #e3eaef}
tr:nth-child(even){background:#f5f8fb}
tr:has(td:first-child strong){background:#e5f5f0}
code{font-size:0.93em;color:#245477}
@media(max-width:740px){article{padding:24px 4%}body{font-size:16px}
figure img{min-width:920px}th,td{font-size:14px}}
@media print{body{background:white;font-size:11pt}article{padding:0}nav{display:none}
h2,h3{break-after:avoid}figure,table,img,tr{break-inside:avoid}
th,td{font-size:8pt;padding:4px}th{color:#172e42}figure,.scroll{overflow:visible}}
"""


def embedded(path: Path) -> str:
    """Encode local figures so the report can be sent as one file."""
    media = "svg+xml" if path.suffix == ".svg" else "jpeg"
    return f"data:image/{media};base64," + base64.b64encode(path.read_bytes()).decode()


def build() -> str:
    """Turn report sections and frame markers into a navigable offline page."""
    source = Path("REPORT.md").read_text("utf8")
    page = markdown.markdown(source, extensions=["tables"])
    nav = []
    for number, name in enumerate(
        ("Условия", "Результаты", "Разморозка", "Псевдометки", "Размер дрона", "Примеры", "Вывод"),
        start=1,
    ):
        page = page.replace(f"<h2>{number}.", f'<h2 id="s{number}">{number}.')
        nav.append(f'<a href="#s{number}">{name}</a>')
    page = page.replace("<table>", '<div class="scroll"><table>').replace(
        "</table>", "</table></div>"
    )
    for path in re.findall(r'src="(results/[a-z]+\.svg)"', page):
        page = page.replace(f'src="{path}"', f'src="{embedded(Path(path))}"')
    for key in re.findall(r"<!-- frame:(\d{5}) -->", page):
        image = embedded(Path("results/gallery") / f"{key}.jpg")
        page = page.replace(
            f"<!-- frame:{key} -->",
            f'<figure><img alt="DUT {key}, разметка и два детектора" src="{image}"></figure>',
        )
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DUT Anti-UAV · сравнение восьми экспериментов</title>
<style>{STYLE}</style></head>
<body><article><header>ДЗ №1 &nbsp; / &nbsp; DUT ANTI-UAV DETECTION</header>
<nav>{"".join(nav)}</nav>{page}</article></body></html>"""


if __name__ == "__main__":
    Path("REPORT.html").write_text(build(), encoding="utf8")
