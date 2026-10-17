"""Fetches the pinned browser libraries the visual frame loads into client/vendor and checks
each download against a pinned sha256 before anything lands in place.
"""

import hashlib
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parent.parent
VENDOR = REPO / "client" / "vendor"
NPM = "https://registry.npmjs.org"

KATEX_FAMILIES = (
    "KaTeX_AMS-Regular",
    "KaTeX_Caligraphic-Bold",
    "KaTeX_Caligraphic-Regular",
    "KaTeX_Fraktur-Bold",
    "KaTeX_Fraktur-Regular",
    "KaTeX_Main-Bold",
    "KaTeX_Main-BoldItalic",
    "KaTeX_Main-Italic",
    "KaTeX_Main-Regular",
    "KaTeX_Math-BoldItalic",
    "KaTeX_Math-Italic",
    "KaTeX_SansSerif-Bold",
    "KaTeX_SansSerif-Italic",
    "KaTeX_SansSerif-Regular",
    "KaTeX_Script-Regular",
    "KaTeX_Size1-Regular",
    "KaTeX_Size2-Regular",
    "KaTeX_Size3-Regular",
    "KaTeX_Size4-Regular",
    "KaTeX_Typewriter-Regular",
)
KATEX_FONTS = {
    f"package/dist/fonts/{family}.{suffix}": VENDOR / "katex" / "fonts" / f"{family}.{suffix}"
    for family in KATEX_FAMILIES
    for suffix in ("ttf", "woff", "woff2")
}


class Asset(NamedTuple):
    name: str
    url: str
    sha256: str
    members: dict[str, Path]  # tar member -> destination; {"": path} for a bare file


ASSETS = [
    Asset(
        name="mermaid",
        url="https://cdn.jsdelivr.net/npm/mermaid@12.0.0/dist/mermaid.min.js",
        sha256="28fca7ae6ebc7ed7bb63bde63136a74bfef14f296a57e403657eeb8b32836073",
        members={"": VENDOR / "mermaid.min.js"},
    ),
    Asset(
        name="plotly",
        url=f"{NPM}/plotly.js-dist-min/-/plotly.js-dist-min-4.1.0.tgz",
        sha256="536085ec2cbfdaa8d9b2ca1f41d71539daee2f956a49d5939f381938dd27e075",
        members={"package/plotly.min.js": VENDOR / "plotly.min.js"},
    ),
    Asset(
        name="katex",
        url=f"{NPM}/katex/-/katex-0.18.7.tgz",
        sha256="9a80a3fba2367e99bf67b52bfff52e9534c8c7f198e4eaa12699e4f1df9a0bda",
        members={
            "package/dist/katex.min.js": VENDOR / "katex" / "katex.min.js",
            "package/dist/katex.min.css": VENDOR / "katex" / "katex.min.css",
            **KATEX_FONTS,
        },
    ),
    Asset(
        name="p5",
        url=f"{NPM}/p5/-/p5-2.3.3.tgz",
        sha256="c13125922d6ffca04d8b5c8623b98974babeacabe794ac21c5428c4b3fa5632d",
        members={"package/lib/p5.min.js": VENDOR / "p5.min.js"},
    ),
    Asset(
        name="d3",
        url=f"{NPM}/d3/-/d3-7.9.0.tgz",
        sha256="7e36605710a2ba54846797c8c6d888911341b215ae53257dc32a49a0b824355e",
        members={"package/dist/d3.min.js": VENDOR / "d3.min.js"},
    ),
    Asset(
        name="gsap",
        url="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js",
        sha256="92bb9a96476f983d212a2bc4f54c889039c1696dd4461d40a736860938570fbb",
        members={"": VENDOR / "gsap.min.js"},
    ),
    Asset(
        name="mathjax",
        url=f"{NPM}/mathjax/-/mathjax-4.1.3.tgz",
        sha256="b7109f516f3d842de62b95d653e35fa0976dc223706a2a77440e7f7723f0c54d",
        members={"package/mml-svg.js": VENDOR / "mathjax" / "mml-svg.js"},
    ),
    Asset(
        name="dagre",
        url=f"{NPM}/@dagrejs/dagre/-/dagre-3.1.1.tgz",
        sha256="6db2c35cf4c52cd1cd3a87c3a97c7c5fa559deaf4e452f67aab4008e00ca28c4",
        members={"package/dist/dagre.min.js": VENDOR / "dagre.min.js"},
    ),
    Asset(
        name="mathjax-font",
        url=f"{NPM}/@mathjax/mathjax-newcm-font/-/mathjax-newcm-font-4.1.3.tgz",
        sha256="87d7b869c6a2a6169d9a53acc4eab6c846a9cbe11752738226461bb5070c8b88",
        members={
            "package/svg/dynamic/double-struck.js": VENDOR
            / "mathjax"
            / "svg"
            / "dynamic"
            / "double-struck.js",
            "package/svg/dynamic/script.js": VENDOR / "mathjax" / "svg" / "dynamic" / "script.js",
            "package/svg/dynamic/monospace.js": VENDOR
            / "mathjax"
            / "svg"
            / "dynamic"
            / "monospace.js",
        },
    ),
    Asset(
        name="mathjax-litedom",
        url=f"{NPM}/mathjax/-/mathjax-4.1.3.tgz",
        sha256="b7109f516f3d842de62b95d653e35fa0976dc223706a2a77440e7f7723f0c54d",
        members={"package/adaptors/liteDOM.js": VENDOR / "mathjax" / "adaptors" / "liteDOM.js"},
    ),
    Asset(
        name="mathjax-font-licence",
        url="https://cdn.jsdelivr.net/npm/web-computer-modern@1.1.0-new-cm-7-0-2/LICENSE.txt",
        sha256="a746108477b2fa685845e7596b7ad8342bc358704b2b7da355f2df0a0cb8ad85",
        members={"": VENDOR / "mathjax" / "GUST-FONT-LICENSE.txt"},
    ),
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(archive: Path, members: dict[str, Path]) -> None:
    with tarfile.open(archive) as tar:
        for member, destination in members.items():
            info = tar.getmember(member)
            if not info.isfile():
                raise SystemExit(f"{member} is not a regular file")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(info) as source, destination.open("wb") as target:
                target.write(source.read())


def fetch(asset: Asset) -> None:
    first = next(iter(asset.members.values()))
    first.parent.mkdir(parents=True, exist_ok=True)
    part = first.with_name(first.name + ".part")
    with urllib.request.urlopen(asset.url) as response, part.open("wb") as target:
        shutil.copyfileobj(response, target)
    digest = sha256_of(part)
    if digest != asset.sha256:
        part.unlink()
        raise SystemExit(f"{asset.name}: sha256 mismatch, expected {asset.sha256}, got {digest}")
    if "" in asset.members:
        os.replace(part, first)
        return
    extract(part, asset.members)
    part.unlink()
    (VENDOR / f"{asset.name}.sha256").write_text(asset.sha256)


def main() -> None:
    VENDOR.mkdir(parents=True, exist_ok=True)
    for asset in ASSETS:
        if "" in asset.members:
            verified = sha256_of(asset.members[""]) if asset.members[""].is_file() else ""
        else:
            stamp = VENDOR / f"{asset.name}.sha256"
            verified = stamp.read_text() if stamp.is_file() else ""
        present = verified == asset.sha256 and all(
            destination.is_file() for destination in asset.members.values()
        )
        if present:
            status = "present"
        else:
            fetch(asset)
            status = "downloaded"
        size = sum(destination.stat().st_size for destination in asset.members.values())
        print(f"{status:<10}  {asset.name}  {size} bytes")


if __name__ == "__main__":
    main()
