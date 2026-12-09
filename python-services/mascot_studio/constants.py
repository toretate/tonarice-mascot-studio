"""マスコット制作スタジオ CLI の共通定数定義。"""

SCHEMA_VERSION = 1

# 座標系仕様（制作キャンバスおよび tonarice 本体表示要件）
NORMALIZED_WIDTH = 1024
NORMALIZED_HEIGHT = 1280
NORMALIZED_SIZE = (NORMALIZED_WIDTH, NORMALIZED_HEIGHT)

VIEWER_STAGE_WIDTH = 1024
VIEWER_STAGE_HEIGHT = 768
VIEWER_STAGE_SIZE = (VIEWER_STAGE_WIDTH, VIEWER_STAGE_HEIGHT)

# 画像アップロード・デコード時の安全制限値
MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_IMAGE_DIM = 8192
MAX_IMAGE_PIXELS = 33_554_432
ALLOWED_IMAGE_FORMATS = frozenset({"PNG", "WEBP", "JPEG"})

# CLI 終了コード（呼び出し元の機械判定用）
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INVALID_INPUT = 2
EXIT_REVISION_CONFLICT = 3
EXIT_MODEL_MISSING = 4
EXIT_QA_FAILED = 5
EXIT_CLOUD_API_ERROR = 6

# クラウド・外部ルータ・ローカル VLM の既定設定
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GEMINI_IMAGE_MODEL = "gemini-2.5-flash-image"
DEFAULT_GEMINI_NANOBANANA3_MODEL = "gemini-3.1-flash-image"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_IMAGE_MODEL = "gpt-image-2"
DEFAULT_OPENROUTER_MODEL = "google/gemini-2.5-flash"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_LMSTUDIO_BASE_URL = "http://127.0.0.1:1234/v1/chat/completions"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1/chat/completions"
DEFAULT_CLOUD_TIMEOUT_SEC = 30.0
DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC = 90.0

# ComfyUI ローカル生成プロバイダの既定設定
DEFAULT_COMFYUI_BASE_URL = "http://127.0.0.1:8188"
DEFAULT_COMFYUI_TIMEOUT_SEC = 180.0
DEFAULT_COMFYUI_VIDEO_TIMEOUT_SEC = 900.0
DEFAULT_COMFYUI_POLL_INTERVAL_SEC = 0.75
DEFAULT_COMFYUI_QWEN21_UNET = "qwen_image_2.1_int8_convrot.safetensors"
DEFAULT_COMFYUI_QWEN21_CLIP = "qwen3vl_8b_int8_convrot.safetensors"
DEFAULT_COMFYUI_QWEN21_VAE = "qwen_image_2.1_vae_bf16.safetensors"
DEFAULT_COMFYUI_QWEN21_LORA = r"qwen_21\p_qwen_image_2.1_8step_v0.1.safetensors"
DEFAULT_COMFYUI_MINIMAX_H3_WORKFLOW = "aiservice/image/comfy_workflows/API_video_minimax_h3_r2v.json"
DEFAULT_COMFYUI_MINIMAX_H3_I2V_WORKFLOW = "aiservice/image/comfy_workflows/API_video_minimax_h3_i2v.json"
DEFAULT_COMFYUI_SEETHROUGH_TIMEOUT_SEC = 720.0
DEFAULT_SEETHROUGH_LAYERDIFF_MODEL = "layerdifforg/seethroughv0.0.2_layerdiff3d"
DEFAULT_SEETHROUGH_DEPTH_MODEL = "layerdifforg/seethroughv0.0.1_marigold"

# 眉レイヤー配置モード（前髪サンドイッチ・裏配置・透け重畳・表情パッチ）
EYEBROW_MODES = ("sandwich_translucent", "behind_front_hair", "overlay_translucent", "face_patch")

# 許可される識別子パターン
IDENTIFIER_PATTERN = r"^[a-zA-Z0-9_-]{1,64}$"
