"""
Test setup: stub out src.llm so tests run offline without torch,
transformers or a Gemini API key.
"""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if "src.llm" not in sys.modules:
    fake_llm = types.ModuleType("src.llm")

    def build_context(chunks, max_chars_per_chunk=600):
        return "\n\n".join(c["text"][:max_chars_per_chunk] for c in chunks)

    def build_prompt(context, question):
        return f"Q: {question}\nC: {context}"

    def generate_answer(prompt, llm_pipeline, **kwargs):
        # Echo the first context line: a crude but deterministic "answer".
        return prompt.split("C: ", 1)[1].split(".")[0]

    def generate_answer_gemini(prompt):
        return generate_answer(prompt, None)

    fake_llm.build_context = build_context
    fake_llm.build_prompt = build_prompt
    fake_llm.generate_answer = generate_answer
    fake_llm.generate_answer_gemini = generate_answer_gemini
    fake_llm.build_summary_prompt = lambda text: text
    fake_llm.build_final_review_prompt = lambda text: text
    fake_llm.load_llm = lambda *a, **k: {}
    sys.modules["src.llm"] = fake_llm
