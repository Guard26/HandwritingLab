"""统一配置中心、路径解析与跨平台系统字体发现。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from PIL import ImageFont


def is_cjk(ch: str) -> bool:
    """判断单字符是否为常用中日韩统一表意汉字。"""
    if len(ch) != 1:
        return False
    code = ord(ch)
    return (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF)


def find_project_root(start: Optional[Path] = None) -> Path:
    """自动向上定位项目根目录（包含 pyproject.toml 或 configs/）。"""
    env_root = os.environ.get("HWLAB_ROOT")
    if env_root:
        p = Path(env_root).expanduser().resolve()
        if p.exists():
            return p

    cur = (start or Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in [cur, *cur.parents]:
        if (parent / "pyproject.toml").exists() or (parent / "configs").exists():
            return parent
    return Path.cwd().resolve()


_FONT_CANDIDATES: Dict[str, List[str]] = {
    "math": [r"C:\Windows\Fonts\cambria.ttc", r"C:\Windows\Fonts\seguisym.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "/System/Library/Fonts/Supplemental/STIXGeneral.ttf"],
    "song": [
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\simsunb.ttf",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
    ],
    "sans": [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ],
    "sans_bold": [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ],
    "kai": [
        r"C:\Windows\Fonts\simkai.ttf",
        r"C:\Windows\Fonts\STKAITI.TTF",
        "/System/Library/Fonts/Supplemental/Kaiti.ttc",
        "/usr/share/fonts/truetype/arphic/ukai.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
    ],
}


@lru_cache(maxsize=16)
def find_system_font_path(kind: str = "song") -> Optional[str]:
    """跨平台查找可用中文字体路径。"""
    for candidate in _FONT_CANDIDATES.get(kind, _FONT_CANDIDATES["sans"]):
        if os.path.exists(candidate):
            return candidate
    return None


@lru_cache(maxsize=64)
def load_pil_font(kind: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """带缓存加载 PIL 字体对象，避免在循环中重复解析数 MB 字体文件。"""
    path = find_system_font_path(kind)
    if path:
        return ImageFont.truetype(path, size=max(8, int(size)))
    return ImageFont.load_default()


def personal_home(root: Path) -> Path:
    override = os.environ.get("HWLAB_HOME")
    return Path(override).expanduser().resolve() if override else root / "local"


def resolve_path(raw: Optional[str | Path], base_dir: Path) -> Optional[Path]:
    if raw is None or raw == "":
        return None
    p = Path(raw).expanduser()
    if os.environ.get("HWLAB_HOME"):
        legacy = (base_dir / "local").resolve()
        absolute = (base_dir / p).resolve()
        if absolute.is_relative_to(legacy):
            return personal_home(base_dir) / absolute.relative_to(legacy)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


@dataclass
class PathsConfig:
    fontdiffuser_dir: Path
    base_ckpt_dir: Path
    personal_ckpt_dir: Path
    templates_dir: Path
    filled_sheets_dir: Path
    dataset_dir: Path
    glyph_cache_dir: Path
    output_dir: Path

    @property
    def chars_96_dir(self) -> Path:
        return self.dataset_dir / "chars_96"

    @property
    def chars_128_dir(self) -> Path:
        return self.dataset_dir / "chars_128"

    @property
    def chars_natural_dir(self) -> Path:
        return self.dataset_dir / "chars_natural"

    @property
    def previews_dir(self) -> Path:
        return self.dataset_dir / "previews"

    @property
    def dataset_manifest_path(self) -> Path:
        return self.dataset_dir / "dataset_manifest.json"

    @property
    def natural_index_path(self) -> Path:
        return self.chars_natural_dir / "natural_index.json"

    @property
    def template_manifest_path(self) -> Path:
        return self.templates_dir / "template_manifest.json"

    @property
    def runtime_status_path(self) -> Path:
        return self.output_dir.parent / "runtime_status.json"

    @property
    def textbooks_dir(self) -> Path:
        return self.output_dir.parent / "textbooks"


@dataclass
class ModelConfig:
    resolution: int = 96
    guidance_scale: float = 6.0
    num_inference_steps: int = 0     # 0/"auto" 自动适配（CUDA=12步, XPU/MPS=10步, CPU=8步）
    batch_size: int = 0              # 0/"auto" 按实时可用显存与功耗模式自动适配，强制受安全上限保护
    precision: str = "auto"          # "auto"(新N卡/XPU/新CPU用bf16，老N卡/MPS用fp16，老CPU用fp32)
    device: str = "auto"             # "auto"(cuda->xpu->mps->cpu) | "cuda" | "xpu" | "mps" | "cpu"
    power_mode: str = "balanced"     # "eco"(静音不卡网课) | "balanced"(默认后台礼让不卡日常) | "turbo"(全速)
    split_cfg: bool = True           # 拆分 CFG 前向：显存省 ~42% 且吞吐不降反增
    cfg_cutoff_ratio: float = 0.65   # 区间 CFG：前 65% 步锁骨架，后 35% 低噪精细步免 uncond 提速 ~19%
    use_bf16: bool = True            # 兼容旧版配置文件字段（新版优先读取 precision）
    hanzi_mode: str = "auto"         # "auto"(GPU走ai_only, CPU走hybrid亲笔直出) | "ai_only" | "hybrid"
    style_retrieval: str = "ids"     # "ids"(推理期IDS结构感知风格检索，推荐) | "aspect"(跨体态轮换)
    min_variants: int = 1            # 全文仅出现1次的生僻字只算1个变体，极速省算力
    max_variants: int = 0            # 0/"auto" 按硬件档位自动选择 (CPU:1, 低显存/XPU/MPS:2, 8G:3, 12G+:4)
    augment_repeated_natural: bool = True


@dataclass
class RenderConfig:
    paper: str = "configs/papers/blank_a4.yaml"
    stroke_weight: float = 1.0
    dpi: float = 220.0
    jpeg_quality: int = 86
    seed: int = 2026
    qa_enabled: bool = False        # 开启后渲染同时产出「标准字 vs AI手写」质检板供 Agent 视觉复查
    strict_ui_approval: bool = False  # 设为 True 时最终批准仅限 Studio UI 或本地 CLI，拒绝 MCP 委托批准
    max_pdf_mb: float = 20.0


@dataclass
class HeaderSlot:
    key: str
    x0: int
    x1: int
    baseline_y: int
    em: float
    align: str = "left"


@dataclass
class PaperLayout:
    margin_left: int = 160
    margin_right: int = 1892
    content_top: int = 240
    content_bottom: int = 2700
    em_body: float = 68.0
    line_step: float = 110.0
    greedy_over_px: float = 58.0


@dataclass
class PaperConfig:
    name: str
    description: str
    background_image: Optional[Path]
    page_size: Tuple[int, int]
    dpi: float = 245.0
    paper_tint: Tuple[int, int, int] = (253, 252, 249)
    ruled_lines: bool = False
    ruled_color: Tuple[int, int, int] = (222, 230, 240)
    layout: PaperLayout = field(default_factory=PaperLayout)
    header_slots: List[HeaderSlot] = field(default_factory=list)

    @classmethod
    def load(cls, paper_ref: str | Path, project_root: Optional[Path] = None) -> "PaperConfig":
        root = project_root or find_project_root()
        ref_str = str(paper_ref)
        candidates = [
            Path(ref_str),
            root / ref_str,
            root / "configs" / "papers" / f"{ref_str}.yaml",
            root / "configs" / "papers" / ref_str,
        ]
        cfg_path = next((p.resolve() for p in candidates if p.exists() and p.is_file()), None)
        if cfg_path is None:
            raise FileNotFoundError(f"未找到纸张配置文件: {paper_ref}")

        with open(cfg_path, "r", encoding="utf-8") as f:
            raw: Dict[str, Any] = yaml.safe_load(f) or {}

        bg = resolve_path(raw.get("background_image"), root)
        lay_raw = raw.get("layout", {})
        layout = PaperLayout(
            margin_left=int(lay_raw.get("margin_left", 160)),
            margin_right=int(lay_raw.get("margin_right", 1892)),
            content_top=int(lay_raw.get("content_top", 240)),
            content_bottom=int(lay_raw.get("content_bottom", 2700)),
            em_body=float(lay_raw.get("em_body", 68.0)),
            line_step=float(lay_raw.get("line_step", 110.0)),
            greedy_over_px=float(lay_raw.get("greedy_over_px", 58.0)),
        )
        slots = [
            HeaderSlot(
                key=str(s["key"]),
                x0=int(s["x0"]),
                x1=int(s["x1"]),
                baseline_y=int(s["baseline_y"]),
                em=float(s.get("em", 50.0)),
                align=str(s.get("align", "left")),
            )
            for s in raw.get("header_slots", [])
        ]
        ps = raw.get("page_size", [2052, 2902])
        tint = raw.get("paper_tint", [253, 252, 249])
        rcol = raw.get("ruled_color", [222, 230, 240])
        return cls(
            name=str(raw.get("name", cfg_path.stem)),
            description=str(raw.get("description", "")),
            background_image=bg,
            page_size=(int(ps[0]), int(ps[1])),
            dpi=float(raw.get("dpi", 245.0)),
            paper_tint=(int(tint[0]), int(tint[1]), int(tint[2])),
            ruled_lines=bool(raw.get("ruled_lines", False)),
            ruled_color=(int(rcol[0]), int(rcol[1]), int(rcol[2])),
            layout=layout,
            header_slots=slots,
        )


@dataclass
class ProfileConfig:
    project_root: Path
    profile_path: Path
    paths: PathsConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    default_header: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        profile_path: Optional[str | Path] = None,
        project_root: Optional[Path] = None,
    ) -> "ProfileConfig":
        root = project_root or find_project_root()
        if profile_path is not None:
            p = resolve_path(profile_path, root)
            if p is None or not p.exists():
                raise FileNotFoundError(f"未找到配置文件: {profile_path}")
        else:
            local_p = personal_home(root) / "profile.yaml"
            example_p = root / "configs" / "profiles" / "example_profile.yaml"
            p = local_p if local_p.exists() else example_p

        with open(p, "r", encoding="utf-8") as f:
            raw: Dict[str, Any] = yaml.safe_load(f) or {}

        pr = raw.get("paths", {})
        paths = PathsConfig(
            fontdiffuser_dir=resolve_path(pr.get("fontdiffuser_dir", "FontDiffuser"), root),
            base_ckpt_dir=resolve_path(pr.get("base_ckpt_dir", "FontDiffuser/ckpt"), root),
            personal_ckpt_dir=resolve_path(pr.get("personal_ckpt_dir", "local/ckpt/personal_v1"), root),
            templates_dir=resolve_path(pr.get("templates_dir", "local/templates"), root),
            filled_sheets_dir=resolve_path(pr.get("filled_sheets_dir", "local/filled_sheets"), root),
            dataset_dir=resolve_path(pr.get("dataset_dir", "local/dataset"), root),
            glyph_cache_dir=resolve_path(pr.get("glyph_cache_dir", "local/glyph_cache"), root),
            output_dir=resolve_path(pr.get("output_dir", "local/output"), root),
        )

        def _parse_auto_int(val: Any, default: int = 0) -> int:
            if val is None:
                return default
            if isinstance(val, str) and val.strip().lower() in ("", "auto"):
                return 0
            return int(val)

        mr = raw.get("model", {})
        legacy_var = mr.get("variants_per_ai_char")
        raw_max_v = mr.get("max_variants", legacy_var if legacy_var is not None else 0)
        model = ModelConfig(
            resolution=int(mr.get("resolution", 96)),
            guidance_scale=float(mr.get("guidance_scale", 6.0)),
            num_inference_steps=_parse_auto_int(mr.get("num_inference_steps", 0), 0),
            batch_size=_parse_auto_int(mr.get("batch_size", 0), 0),
            precision=str(mr.get("precision", "auto")),
            device=str(mr.get("device", "auto")),
            power_mode=str(mr.get("power_mode", "balanced")),
            split_cfg=bool(mr.get("split_cfg", True)),
            cfg_cutoff_ratio=float(mr.get("cfg_cutoff_ratio", 0.65)),
            use_bf16=bool(mr.get("use_bf16", True)),
            hanzi_mode=str(mr.get("hanzi_mode", "auto")),
            style_retrieval=str(mr.get("style_retrieval", "ids")),
            min_variants=int(mr.get("min_variants", 1)),
            max_variants=_parse_auto_int(raw_max_v, 0),
            augment_repeated_natural=bool(mr.get("augment_repeated_natural", True)),
        )

        rr = raw.get("render", {})
        render = RenderConfig(
            paper=str(rr.get("paper", "configs/papers/blank_a4.yaml")),
            stroke_weight=float(rr.get("stroke_weight", 1.0)),
            dpi=float(rr.get("dpi", 220.0)),
            jpeg_quality=int(rr.get("jpeg_quality", 86)),
            seed=int(rr.get("seed", 2026)),
            qa_enabled=bool(rr.get("qa_enabled", False)),
            strict_ui_approval=bool(rr.get("strict_ui_approval", False)),
            max_pdf_mb=float(rr.get("max_pdf_mb", 20.0)),
        )

        hdr = {str(k): str(v) for k, v in (raw.get("default_header") or {}).items()}
        return cls(
            project_root=root,
            profile_path=p,
            paths=paths,
            model=model,
            render=render,
            default_header=hdr,
        )
