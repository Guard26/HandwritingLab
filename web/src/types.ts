export type ThemeMode = 'system' | 'light' | 'dark';
export type TabId = 'prepare' | 'workspace' | 'render' | 'capture' | 'settings';
export type BridgeMode = 'mcp_app' | 'local_http';

export interface DoctorInfo {
  version: string;
  project_root: string;
  profile_path: string;
  hardware?: {tier?: string};
  gpu: {
    available: boolean;
    backend?: string;
    tier?: string;
    name?: string | null;
    vram_gb?: number | null;
    vram_free_gb?: number | null;
    bf16_supported?: boolean;
    fp16_supported?: boolean;
    amp_dtype?: string;
    recommended_batch?: number;
    recommended_steps?: number;
    recommended_max_variants?: number;
    diagnostic_warning?: string | null;
    diagnostic_fix_cmd?: string | null;
  };
  models: {
    fontdiffuser_repo: boolean;
    base_models_ready?: boolean;
    base_content_encoder: boolean;
    personal_ckpt_ready: boolean;
    personal_ckpt_dir: string;
    personal_ckpt_mb: number;
  };
  glyphs: {
    natural_index_ready: boolean;
    natural_unique_chars: number;
    natural_compounds: number;
    ai_cached_chars: number;
  };
  paper: {
    name?: string;
    background_exists?: boolean;
    background_image?: string | null;
    error?: string;
  };
}

export interface PaperOption {
  name: string;
  description: string;
  path: string;
}

export interface TextbookMeta {
  id: string;
  title: string;
  source_name: string;
  total_pages: number;
  is_scanned_pdf: boolean;
  has_toc: boolean;
  chapter_count: number;
}

export interface ChapterHit {
  book_id: string;
  book_title: string;
  id: string;
  level: number;
  title: string;
  start_page: number;
  end_page: number;
  page_count: number;
}

export interface RecentMdItem {
  path: string;
  name: string;
  parent: string;
  mtime: number;
}

export interface ExperimentMaterial {
  thumbnail?: string;
  page_count?: number;
  id: string;
  kind: 'handout' | 'raw_data' | 'unclassified';
  name: string;
  path: string;
  ext: string;
  size_kb: number;
  append_to_pdf: boolean;
  missing?: boolean;
}

export interface WorkspaceSummary {
  id: string;
  name: string;
  workspace_dir: string;
  active_md?: string | null;
  materials_count: number;
  updated_at: number;
}

export interface WorkflowStatusSummary {
  state: string;
  revision: number;
  can_render: boolean;
  approval_valid: boolean;
  approval_stale_reason?: string | null;
  approval_hash?: string | null;
  ready_for_final_pdf: boolean;
  issue_counts: Record<string, number>;
  issues: any[];
  concise_issues: string;
}

export interface StudioState {
  doctor: DoctorInfo;
  default_export_dir?: string;
  pending_materials_count?: number;
  papers: PaperOption[];
  default_header: Record<string, string>;
  render_defaults: {
    paper: string;
    stroke_weight: number;
    hanzi_mode: string;
    style_retrieval: string;
    max_variants: number;
    qa_enabled: boolean;
    strict_ui_approval?: boolean;
  };
  textbooks: TextbookMeta[];
  active_workspace_id?: string | null;
  active_workspace?: Record<string, any> | null;
  workspaces?: WorkspaceSummary[];
  workflow_status?: WorkflowStatusSummary | null;
  materials: ExperimentMaterial[];
  session: {
    active_md?: string | null;
    last_md?: string | null;
    last_pdf?: string | null;
    last_preview_dir?: string | null;
    last_layout_boxes?: string | null;
    last_pages?: number;
    last_paper?: string | null;
    last_stroke_weight?: number;
    header_revision?: number;
    cached_render?: boolean;
    md_hash?: string;
    render_seconds?: number;
    last_header?: Record<string, string>;
    materials?: ExperimentMaterial[];
    updated_at?: number;
  };
  recent_mds: RecentMdItem[];
}

export interface GlyphBox {
  sample_id?:string; sha256?:string;
  ch: string;
  x: number;
  y: number;
  w: number;
  h: number;
  src: string;
  v: number;
}

export interface FidelityEntry {
  score: number;
  recall: number;
  flagged: boolean;
}

export interface RenderPageData {
  body_pages?: number;
  is_attachment?: boolean;
  preview_dir: string;
  page_num: number;
  total_pages: number;
  orig_size: [number, number];
  scaled_size: [number, number];
  image_path: string;
  data_url: string;
  boxes: GlyphBox[];
  fidelity_map: Record<string, FidelityEntry>;
  flagged_count: number;
  fallback_hanzi?: number;
  fallback_symbols?: number;
  fallback_count?: number | null;
}

export interface GlyphCompareItem {
  sample_id?:string; source?:string;
  char: string;
  variant: number;
  total_variants: number;
  ref_data_url: string;
  gen_data_url?: string | null;
  fidelity?: {
    score: number;
    recall: number;
    precision: number;
    ink_ratio: number;
  } | null;
}

export interface MarkdownFigureItem {
  name: string;
  path: string;
  folder: string;
  mtime_ns?: number;
  size?: number;
  version?: string;
}

export interface ReviewBlock {
  line: number;
  kind: string;
  text: string;
  level: number;
  prefix: string;
  path?: string;
  version?: string;
  warning?: string;
}

export interface MarkdownDocData {
  blocks: ReviewBlock[];
  figures_hash: string;
  math_warnings: {line:number; message:string}[];
  path: string;
  name: string;
  content: string;
  content_hash?: string;
  mtime: number;
  mtime_ns?: number;
  figures: MarkdownFigureItem[];
}
