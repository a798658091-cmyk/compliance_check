"""
全局配置
"""
import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ─── 数据目录 ───────────────────────────────────────────
DATA_DIR = PROJECT_ROOT / "data"
LAWS_DIR = str(DATA_DIR / "laws")
TEST_DOCS_DIR = str(DATA_DIR / "test_docs")

# ─── 向量库 (ChromaDB) ──────────────────────────────────
CHROMA_DB_PATH = str(DATA_DIR / "chroma_db")
CHROMA_COLLECTION_NAME = "law_articles"

# ─── 增量处理追踪 ───────────────────────────────────────
TRACKED_FILES_PATH = str(DATA_DIR / "tracked_files.json")

# ─── 嵌入模型 (BGE-m3) ──────────────────────────────────
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DEVICE = "cuda"  # "cuda" | "cpu"
EMBEDDING_USE_FP16 = True

# 查询侧 instruction prefix（BGE 推荐，非对称检索优化）
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

# ─── Chunk 配置 ─────────────────────────────────────────
# 法条正文超过此字符数时才考虑按款拆分（当前策略为不拆分，此阈值仅作安全阀）
CHUNK_MAX_CHARS = 8000

# ─── LLM API 密钥（模型/参数由各 agent 自行决定）───
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

# ─── 联网法律检索（Reviewer 证据兜底）──────────────────
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
TAVILY_MAX_RESULTS = 5
TAVILY_SEARCH_DEPTH = "advanced"

# ─── Reranker 精排 ──────────────────────────────────────
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_MIN_K = 3           # 保底保留数
RERANKER_GAP_THRESHOLD = 0.05  # Score Gap 绝对值阈值
RETRIEVAL_COARSE_K = 50      # 粗排每路召回数
RETRIEVAL_RRF_K = 25         # RRF 融合后进入精排的候选数
RETRIEVAL_BACKBONE_K = 132   # 合同通则兜底检索召回数（第三编合同·第一分编通则仅132条，全量纳入候选，交给精排筛选真实相关性）
RETRIEVAL_GENERAL_K = 204   # 总则编兜底检索召回数（第一编总则仅204条，全量纳入候选，交给精排筛选真实相关性）

# ─── API 配置 ───────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
