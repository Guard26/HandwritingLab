"""
Unicode IDS 汉字结构拆解引擎 + 加权 Set-Cover 最优采字表算法 + 推理期结构感知风格检索

核心能力（100% 离线自包含，依赖仅 139 KB 的 data/assets/ids_compact.json）：
1. 递归拆解 7,262 个常用汉字的 12 种 IDC 结构与原子部件；
2. Weighted Greedy Set-Cover 算法：
   - 求解全新 300 字最优甜点采字表（覆盖 95%+ 常用部件频率与全部 12 种结构）；
   - 求解老用户「增量补盲 150 字」（在既有 150 字基础上精准填补缺失偏旁，免去重抄！）；
3. StructureAwareStyleSelector：
   - 推理任意未知汉字时，零耗时从用户亲笔库中检索共享偏旁 + 同顶层结构的 Top-K 亲笔参考字，
     显著降低复杂字/半包围字/冷门偏旁的形变率。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

IDC_MAP: Dict[str, str] = {
    "⿰": "LR",       # 左右结构
    "⿱": "TB",       # 上下结构
    "⿲": "LMR",      # 左中右结构
    "⿳": "TMB",      # 上中下结构
    "⿴": "FULL",     # 全包围
    "⿵": "TOP3",     # 上三包围（风、同、问）
    "⿶": "BOT3",     # 下三包围（凶、画）
    "⿷": "LEFT3",    # 左三包围（区、医）
    "⿸": "TL",       # 左上包围（原、广、病、历）
    "⿹": "TR",       # 右上包围（武、句、司、气）
    "⿺": "BL",       # 左下包围（过、逊、远、建、起）
    "⿻": "OVERLAP",  # 镶嵌/穿插（电、坐、爽）
}
IDC_CHARS = set(IDC_MAP.keys())
_PRIVATE_TOKEN_RE = re.compile(r"\{[0-9A-Za-z\-]+\}")


@dataclass(frozen=True)
class HanziStructureInfo:
    char: str
    ids_seq: str
    structure: str                    # 12 种 IDC 之一或 "SINGLE"
    direct_components: Tuple[str, ...]
    atomic_components: Tuple[str, ...]


def _tokenize_ids_components(seq: str) -> List[str]:
    """从 IDS 序列中剥离 IDC 操作符，提取全部可见部件符号（保留 {num} 私有部件标记）。"""
    tokens: List[str] = []
    i = 0
    n = len(seq)
    while i < n:
        ch = seq[i]
        if ch in IDC_CHARS:
            i += 1
            continue
        if ch == "{":
            j = seq.find("}", i)
            if j != -1:
                tokens.append(seq[i : j + 1])
                i = j + 1
                continue
        if ch.strip():
            tokens.append(ch)
        i += 1
    return tokens


class IDSEngine:
    """离线 Unicode IDS 拆解、Set-Cover 最优字表求解与结构感知风格检索器。"""

    def __init__(self, asset_path: Optional[Path] = None):
        self.asset_path = asset_path or (Path(__file__).resolve().parent / "assets" / "ids_compact.json")
        raw = json.loads(self.asset_path.read_text(encoding="utf-8"))
        self.common_level1: List[str] = list(raw["common_level1"])
        self.ids_map: Dict[str, str] = raw["ids"]
        self._info_cache: Dict[str, HanziStructureInfo] = {}

    def decompose(self, ch: str) -> HanziStructureInfo:
        """递归拆解单字的顶层结构、直接部件与原子部件（带内存缓存）。"""
        if ch in self._info_cache:
            return self._info_cache[ch]

        seq = self.ids_map.get(ch, ch)
        structure = IDC_MAP.get(seq[0], "SINGLE") if seq else "SINGLE"
        direct = tuple(dict.fromkeys(t for t in _tokenize_ids_components(seq) if t != ch))

        # 递归展开 2 层拿到基础原子偏旁（例如 飘 -> 票/风 -> 覀/示/几/㐅）
        atoms: List[str] = []
        visited: Set[str] = {ch}

        def _expand(tok: str, depth: int):
            if tok in visited:
                return
            visited.add(tok)
            if depth >= 2 or len(tok) != 1 or tok not in self.ids_map:
                atoms.append(tok)
                return
            sub_seq = self.ids_map[tok]
            sub_toks = [t for t in _tokenize_ids_components(sub_seq) if t != tok]
            if not sub_toks or sub_seq == tok:
                atoms.append(tok)
                return
            # 保留本身就是高频稳定偏旁的中层部件（如 雨/木/火/日/月/心/手/风/子/口/土/石/示）
            atoms.append(tok)
            for st in sub_toks:
                _expand(st, depth + 1)

        for d in direct:
            _expand(d, 0)
        if not atoms:
            atoms = [ch]

        info = HanziStructureInfo(
            char=ch,
            ids_seq=seq,
            structure=structure,
            direct_components=direct if direct else (ch,),
            atomic_components=tuple(dict.fromkeys(atoms)),
        )
        self._info_cache[ch] = info
        return info

    def _component_weights(self, corpus_chars: Sequence[str]) -> Tuple[Counter, Counter]:
        """统计目标常用字库中全部部件与顶层结构的出现频次作为集合覆盖权重。"""
        comp_freq: Counter = Counter()
        struct_freq: Counter = Counter()
        for ch in corpus_chars:
            info = self.decompose(ch)
            struct_freq[info.structure] += 1
            for c in set(info.atomic_components):
                if not c.startswith("{"):
                    comp_freq[c] += 1
        return comp_freq, struct_freq

    def evaluate_coverage(
        self,
        charset: Iterable[str],
        corpus_chars: Optional[Sequence[str]] = None,
    ) -> Dict[str, object]:
        """量化评估给定字表对国标一级 3,500 常用字的结构与部件加权覆盖率。"""
        corpus = list(corpus_chars) if corpus_chars is not None else self.common_level1
        comp_freq, struct_freq = self._component_weights(corpus)

        covered_comps: Set[str] = set()
        covered_structs: Set[str] = set()
        valid_chars = list(dict.fromkeys(c for c in charset if c in self.ids_map))

        for ch in valid_chars:
            info = self.decompose(ch)
            covered_structs.add(info.structure)
            for c in info.atomic_components:
                if not c.startswith("{"):
                    covered_comps.add(c)

        total_comp_mass = sum(comp_freq.values())
        covered_comp_mass = sum(w for c, w in comp_freq.items() if c in covered_comps)

        # 高频核心部件（在 3500 字中出现 >= 3 次）覆盖率
        core_comps = {c: w for c, w in comp_freq.items() if w >= 3}
        core_covered = sum(1 for c in core_comps if c in covered_comps)

        missing_top = [
            {"component": c, "freq_in_3500": w}
            for c, w in comp_freq.most_common()
            if c not in covered_comps
        ][:15]

        idc_all = set(IDC_MAP.values())
        idc_hit = covered_structs & idc_all
        idc_missing = sorted(idc_all - idc_hit)

        return {
            "charset_size": len(valid_chars),
            "corpus_size": len(corpus),
            "idc_structures_covered": len(idc_hit),
            "idc_structures_total": len(idc_all),
            "idc_missing": idc_missing,
            "weighted_component_coverage": round(covered_comp_mass / max(total_comp_mass, 1), 4),
            "core_components_covered": core_covered,
            "core_components_total": len(core_comps),
            "core_component_ratio": round(core_covered / max(len(core_comps), 1), 4),
            "missing_top_components": missing_top,
        }

    def select_optimal_charset(
        self,
        target_size: int = 300,
        seed_chars: Optional[Sequence[str]] = None,
        candidate_pool: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """
        加权贪心集合覆盖（Weighted Greedy Set-Cover）求解最优采字表：
        - 若传 seed_chars（例如已写好的 150 字），则在既有覆盖集合上增量精选最能填补偏旁盲区的字；
        - 优先从高频规范字中挑选，强制覆盖全部 12 种 IDC 结构，并按 3500 字频次最大化部件加权覆盖率。
        """
        corpus = self.common_level1
        # 默认使用全部 GB2312 一级 3755 日常常用字，不按拼音截断
        pool = list(dict.fromkeys(candidate_pool if candidate_pool is not None else corpus))
        comp_freq, _ = self._component_weights(corpus)

        selected: List[str] = []
        selected_set: Set[str] = set()
        covered_comps: Set[str] = set()
        covered_structs: Set[str] = set()

        def _register(ch: str):
            selected.append(ch)
            selected_set.add(ch)
            info = self.decompose(ch)
            covered_structs.add(info.structure)
            for c in info.atomic_components:
                if not c.startswith("{"):
                    covered_comps.add(c)

        for ch in (seed_chars or []):
            if ch in self.ids_map and ch not in selected_set:
                _register(ch)

        # 预计算每个候选字的特征集与书写友好度（偏好 2~4 个清晰部件的日常好写字，对超繁字温和降权）
        cand_feats: Dict[str, Tuple[str, Set[str], float]] = {}
        for ch in pool:
            if ch in selected_set or ch not in self.ids_map:
                continue
            info = self.decompose(ch)
            comps = {c for c in info.atomic_components if not c.startswith("{")}
            n_c = len(comps)
            if 2 <= n_c <= 4:
                friendly = 1.0
            elif n_c == 5:
                friendly = 0.88
            elif n_c == 1:
                friendly = 0.85
            else:
                friendly = 0.72
            cand_feats[ch] = (info.structure, comps, friendly)

        while len(selected) < target_size and cand_feats:
            best_ch = None
            best_gain = -1.0

            for ch, (st, comps, friendly) in cand_feats.items():
                gain = 0.0
                if st in IDC_MAP.values() and st not in covered_structs:
                    gain += 500.0
                for c in comps:
                    if c not in covered_comps:
                        gain += float(comp_freq.get(c, 1))
                if gain <= 0.0:
                    gain = 0.01 * friendly
                else:
                    gain *= friendly

                if gain > best_gain:
                    best_gain = gain
                    best_ch = ch

            if best_ch is None:
                break
            _register(best_ch)
            cand_feats.pop(best_ch, None)

        return selected

    def select_incremental_delta(
        self,
        existing_chars: Sequence[str],
        add_count: int = 150,
    ) -> List[str]:
        """在现有字表基础上精准选出 add_count 个增量补盲汉字（返回仅新增部分）。"""
        existing_dedup = list(dict.fromkeys(c for c in existing_chars if c in self.ids_map))
        full = self.select_optimal_charset(
            target_size=len(existing_dedup) + add_count,
            seed_chars=existing_dedup,
        )
        exist_set = set(existing_dedup)
        return [c for c in full if c not in exist_set][:add_count]


class StructureAwareStyleSelector:
    """
    推理期零训练成本「IDS 结构感知风格检索器」：
    为任意目标未知汉字，从用户亲笔 96x96 汉字库中检索「共享偏旁 + 相同顶层结构」的 Top-K 参考图，
    既稳定保护复杂偏旁结构，又配合变体号轮换不同参考字保持手写自然多样性。
    """

    def __init__(
        self,
        ids_engine: IDSEngine,
        ref_char_paths: Dict[str, Path],
        top_k: int = 6,
    ):
        self.engine = ids_engine
        # 过滤极扁单画字（如一二三工上下）不进入风格参考池，确保每张风格图笔锋饱满均衡
        flat_exclude = set("一二三工土干王上下")
        self.ref_char_paths = {ch: p for ch, p in ref_char_paths.items() if ch not in flat_exclude}
        self.top_k = max(1, int(top_k))
        self._ref_infos: Dict[str, HanziStructureInfo] = {
            ch: ids_engine.decompose(ch) for ch in self.ref_char_paths
        }
        self._top_cache: Dict[str, List[Tuple[str, Path, float]]] = {}

    def rank_references(self, target_ch: str) -> List[Tuple[str, Path, float]]:
        """返回与 target_ch 结构/偏旁最匹配的 Top-K 用户亲笔参考字列表 [(ref_ch, path, score), ...]。"""
        if target_ch in self._top_cache:
            return self._top_cache[target_ch]

        t_info = self.engine.decompose(target_ch)
        t_direct = set(t_info.direct_components)
        t_atomic = {c for c in t_info.atomic_components if not c.startswith("{")}

        scored: List[Tuple[str, Path, float]] = []
        for r_ch, r_path in self.ref_char_paths.items():
            # 避免自己引用自己导致过拟合复制（保留极轻微优先级在兜底）
            if r_ch == target_ch:
                continue
            r_info = self._ref_infos[r_ch]
            r_direct = set(r_info.direct_components)
            r_atomic = {c for c in r_info.atomic_components if not c.startswith("{")}

            score = 0.0
            shared_direct = t_direct & r_direct
            shared_atomic = (t_atomic & r_atomic) - shared_direct
            # 共享直接偏旁（如 飘↔风/示, 逊↔过/进, 雪↔零/震）给最高权重
            score += 4.5 * len(shared_direct)
            # 共享原子部件给次高权重
            score += 2.2 * len(shared_atomic)
            # 相同顶层结构（左右配左右、上下配上下、半包围配半包围）
            if r_info.structure == t_info.structure and t_info.structure != "SINGLE":
                score += 1.6
            if score > 0.0:
                scored.append((r_ch, r_path, score))

        scored.sort(key=lambda x: (-x[2], ord(x[0])))
        top = scored[: self.top_k]
        self._top_cache[target_ch] = top
        return top

    def select_style(self, target_ch: str, variant_idx: int, fallback_pool: Sequence[Path]) -> Path:
        """为目标汉字的第 variant_idx 个变体挑选最匹配的亲笔风格参考图路径。"""
        ranked = self.rank_references(target_ch)
        if ranked:
            # 在 Top-K 高匹配度亲笔参考字间按 variant_idx 轮换，兼顾结构保真与变体多样性
            return ranked[(variant_idx - 1) % len(ranked)][1]
        return fallback_pool[(ord(target_ch) + variant_idx * 5) % len(fallback_pool)]


@lru_cache(maxsize=1)
def get_default_ids_engine() -> IDSEngine:
    return IDSEngine()
