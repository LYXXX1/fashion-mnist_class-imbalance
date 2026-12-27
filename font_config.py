"""统一配置 Matplotlib 中文字体。"""
from pathlib import Path
import matplotlib
from matplotlib import font_manager

def configure_chinese_font():
    candidates = [
        # Windows 常见中文字体
        Path(r"C:/Windows/Fonts/msyh.ttc"),
        Path(r"C:/Windows/Fonts/msyh.ttf"),
        Path(r"C:/Windows/Fonts/simhei.ttf"),
        # macOS
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/System/Library/Fonts/STHeiti Medium.ttc"),
        # Linux 常见 Noto / 文泉驿字体
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
    ]
    # First prefer an explicit font file so the selected face is known to contain CJK glyphs.
    for path in candidates:
        if path.is_file():
            try:
                font_manager.fontManager.addfont(str(path))
                name = font_manager.FontProperties(fname=str(path)).get_name()
                matplotlib.rcParams["font.family"] = name
                matplotlib.rcParams["axes.unicode_minus"] = False
                matplotlib.rcParams["pdf.fonttype"] = 42
                matplotlib.rcParams["ps.fonttype"] = 42
                return name
            except Exception:
                continue

    # Last-resort discovery for environments with fonts registered under a different path.
    preferred = ("Microsoft YaHei", "SimHei", "PingFang SC",
                 "Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei")
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in available:
            matplotlib.rcParams["font.family"] = name
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name

    raise RuntimeError(
        "未找到可用的中文字体，无法保证图表中文正常显示。"
        "请安装 Microsoft YaHei、Noto Sans CJK 或文泉驿正黑后重新运行绘图脚本。"
    )
