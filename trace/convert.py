import json
import sys
import os
import argparse
from pathlib import Path
from transformers import AutoTokenizer  # 需要 pip install transformers

# ================= 配置 =================
CURRENT_DIR = Path(__file__).resolve().parent
# 回退一级到项目根目录 (LMCache-Agent/opencode)
PROJECT_ROOT = CURRENT_DIR.parent

# 定义默认的输入输出目录 (相对于项目根目录)
DEFAULT_RAW_DIR = CURRENT_DIR / "raw_traces"
DEFAULT_TRACE_DIR = CURRENT_DIR / "traces"

# === Tokenizer 配置 ===
# 这是你要下载的模型名
HF_MODEL_NAME = "unsloth/Meta-Llama-3.1-8B"
# 这是保存到本地的路径
LOCAL_TOKENIZER_PATH = PROJECT_ROOT / "local_tokenizer"

# 全局变量缓存 tokenizer，避免重复加载
_tokenizer = None

def get_tokenizer():
    """
    获取 Tokenizer：
    1. 优先尝试从本地路径加载
    2. 如果本地不存在，则从 HuggingFace 下载并保存到本地
    """
    global _tokenizer
    if _tokenizer is not None:
        return _tokenizer

    print(f"🔍 Checking tokenizer...")
    if LOCAL_TOKENIZER_PATH.exists() and any(LOCAL_TOKENIZER_PATH.iterdir()):
        print(f"   📂 Loading from local: {LOCAL_TOKENIZER_PATH}")
        try:
            _tokenizer = AutoTokenizer.from_pretrained(LOCAL_TOKENIZER_PATH)
        except Exception as e:
            print(f"   ❌ Local load failed ({e}), trying redownload...")
            _tokenizer = None
    
    if _tokenizer is None:
        print(f"   ⬇️  Downloading from HF: {HF_MODEL_NAME}")
        try:
            _tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_NAME)
            print(f"   💾 Saving to: {LOCAL_TOKENIZER_PATH}")
            _tokenizer.save_pretrained(LOCAL_TOKENIZER_PATH)
        except Exception as e:
            print(f"   ❌ Download failed: {e}")
            raise e

    return _tokenizer

def apply_chat_template(messages):
    """
    使用 Tokenizer 的标准模板进行渲染。
    如果失败，回退到手动拼接 (DeepSeek/ChatML 风格)。
    """
    if isinstance(messages, str): return messages
    if not isinstance(messages, list): return str(messages) if messages else ""

    try:
        tokenizer = get_tokenizer()
        # tokenize=False 表示返回字符串而不是 token ID 列表
        # add_generation_prompt=True 表示添加生成所需的引导符（如 <|start_header_id|>assistant...）
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception as e:
        # print(f"⚠️ Template apply failed: {e}, using fallback.")
        pass

    # === Fallback: 手动拼接 (原来的逻辑) ===
    prompt_str = ""
    for msg in messages:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        prompt_str += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    
    prompt_str += "<|im_start|>assistant\n"
    return prompt_str

def process_file(input_file: Path, output_file: Path):
    """处理单个文件"""
    print(f"🔄 Converting: {input_file.name}")
    
    # 确保输出目录存在
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 预加载 Tokenizer，确保只加载一次
    try:
        get_tokenizer()
    except Exception as e:
        print(f"⚠️ Warning: Tokenizer logic failed, will use fallback string concat. Error: {e}")

    count = 0
    try:
        with open(input_file, "r", encoding="utf-8") as fin, \
             open(output_file, "w", encoding="utf-8") as fout:

            for line in fin:
                line = line.strip()
                if not line: continue

                try:
                    record = json.loads(line)
                    raw_input = record.get("input")
                    model = None
                    messages = None

                    if isinstance(raw_input, dict):
                        model = raw_input.get("model")
                        messages = raw_input.get("messages")
                    elif isinstance(raw_input, list):
                        messages = raw_input

                    # 核心改动：使用新的模板应用逻辑
                    flattened_input = apply_chat_template(messages)
                    
                    # Output 处理
                    raw_output = record.get("output")
                    final_output = raw_output
                    if isinstance(raw_output, dict):
                        try:
                            final_output = raw_output['choices'][0]['message']['content']
                        except:
                            final_output = json.dumps(raw_output, ensure_ascii=False)

                    new_record = {
                        "timestamp": record.get("timestamp"),
                        "session_id": record.get("session_id"),
                        "model": model,
                        "input": flattened_input,
                        "output": final_output
                    }

                    fout.write(json.dumps(new_record, ensure_ascii=False) + "\n")
                    count += 1
                except Exception as e:
                    pass # 忽略单行错误
        print(f"   ✅ Done ({count} records) -> {output_file.name}")
    except Exception as e:
        print(f"   ❌ File Error: {e}")

def batch_process():
    """批量处理 raw_traces 下的所有文件"""
    print(f"🚀 Batch Mode: Scanning {DEFAULT_RAW_DIR}...")
    
    if not DEFAULT_RAW_DIR.exists():
        print(f"❌ Error: Raw directory not found: {DEFAULT_RAW_DIR}")
        return

    # 递归查找所有 jsonl 文件 (支持子目录结构)
    jsonl_files = list(DEFAULT_RAW_DIR.rglob("*.jsonl"))
    if not jsonl_files:
        print("⚠️  No .jsonl files found.")
        return

    print(f"Found {len(jsonl_files)} files.")
    
    for input_path in jsonl_files:
        # 计算相对路径，保持目录结构
        # 例如: raw_traces/openai/xxx.jsonl -> traces/openai/xxx.jsonl
        rel_path = input_path.relative_to(DEFAULT_RAW_DIR)
        output_path = DEFAULT_TRACE_DIR / rel_path
        
        process_file(input_path, output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert raw trace files to flattened format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single file with -i flag
  python convert.py -i trace/raw_traces/file.jsonl

  # Process single file with input/output (legacy mode)
  python convert.py trace/raw_traces/file.jsonl trace/traces/file.jsonl

  # Batch process all files in raw_traces
  python convert.py
        """
    )

    parser.add_argument(
        "-i", "--input",
        type=str,
        help="Input file path (relative or absolute)"
    )

    parser.add_argument(
        "-o", "--output",
        type=str,
        help="Output file path (optional, defaults to traces/ directory)"
    )

    # Legacy positional args (for backward compatibility)
    parser.add_argument(
        "positional_input",
        type=str,
        nargs="?",
        help="Input file path (positional, for backward compatibility)"
    )

    parser.add_argument(
        "positional_output",
        type=str,
        nargs="?",
        help="Output file path (positional, for backward compatibility)"
    )

    args = parser.parse_args()

    # Mode 1: Single file processing
    input_file = None
    output_file = None

    if args.input:
        input_file = Path(args.input)
        if args.output:
            output_file = Path(args.output)
        else:
            # Auto-generate output path: traces/{filename}
            output_file = DEFAULT_TRACE_DIR / input_file.name
    elif args.positional_input:
        input_file = Path(args.positional_input)
        output_file = Path(args.positional_output) if args.positional_output else DEFAULT_TRACE_DIR / input_file.name

    if input_file:
        process_file(input_file, output_file)
    # Mode 2: Batch process all files in raw_traces
    else:
        batch_process()