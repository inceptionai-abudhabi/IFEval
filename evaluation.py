import collections
import dataclasses
import json
import os
import regex as re
import regex
import unicodedata

from typing import Dict, Optional, Sequence, Union, List
from collections import defaultdict

from absl import app
from absl import flags
from absl import logging

from if_final import instructions_registry


_INVISIBLE_CHAR_MAP = {
    0x200B: None,   # ZERO WIDTH SPACE
    0x200C: None,   # ZERO WIDTH NON-JOINER
    0x200D: None,   # ZERO WIDTH JOINER
    0xFEFF: None,   # ZERO WIDTH NO-BREAK SPACE (BOM)
    0x00A0: 0x20,   # NO-BREAK SPACE → regular space

    0x202A: None,   # LEFT-TO-RIGHT EMBEDDING
    0x202B: None,   # RIGHT-TO-LEFT EMBEDDING
    0x202C: None,   # POP DIRECTIONAL FORMATTING
    0x202D: None,   # LEFT-TO-RIGHT OVERRIDE
    0x202E: None,   # RIGHT-TO-LEFT OVERRIDE

    0x2066: None,   # LEFT-TO-RIGHT ISOLATE
    0x2067: None,   # RIGHT-TO-LEFT ISOLATE
    0x2068: None,   # FIRST STRONG ISOLATE
    0x2069: None,   # POP DIRECTIONAL ISOLATE

}

def clean_for_english(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_INVISIBLE_CHAR_MAP)
    text = "".join(
        ch for ch in text
        if unicodedata.category(ch) not in ("Cc", "Cf")
    )
    text = re.sub(r"\s+", " ", text)
    return text.strip()



ARABIC_PUNCTUATION = "،؛؟"

_INPUT_DATA = flags.DEFINE_string(
    "input_data", None, "path to input data", required=True
)
_INPUT_RESPONSE_DATA = flags.DEFINE_string(
    "input_response_data", None, "path to input response data", required=False
)
_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir",
    None,
    "Output directory for inference and eval results.",
    required=True,
)

@dataclasses.dataclass
class InputExample:
    key: int
    instruction_id_list: List[str]
    prompt: str
    kwargs: List[Dict[str, Optional[Union[str, int]]]]
    lang: Optional[List[str]] = None

@dataclasses.dataclass
class OutputExample:
    instruction_id_list: List[str]
    prompt: str
    response: str
    follow_all_instructions: bool
    follow_instruction_list: List[bool]

@dataclasses.dataclass
class LanguageCheckExample:
    """Holds the results for language check plus detailed diagnostics."""
    prompt: str
    response: str
    pass_language_check: bool
    valid_en: bool
    valid_ar: bool
    valid_mixed: bool
    repeated_words: bool
    repeated_sentences: bool
    repeated_5_to_12_grams: bool

def read_prompt_list(input_jsonl_filename):
    inputs = []
    with open(input_jsonl_filename, "r") as f:
        for l in f:
            example = json.loads(l)
            inputs.append(
                InputExample(
                    key=example["key"],
                    instruction_id_list=example["instruction_id_list"],
                    prompt=example["prompt"],
                    kwargs=example["kwargs"],
                    lang=example.get("lang"),
                )
            )
    return inputs

def write_outputs(output_jsonl_filename, outputs):
    """Writes outputs to jsonl."""
    assert outputs
    with open(output_jsonl_filename, "w") as f:
        for o in outputs:
            if dataclasses.is_dataclass(o):
                data_dict = dataclasses.asdict(o)
            else:
                data_dict = {
                    attr_name: o.__getattribute__(attr_name)
                    for attr_name in [name for name in dir(o) if not name.startswith("_")]
                }
            f.write(json.dumps(data_dict))
            f.write("\n")

def read_prompt_to_response_dict(input_jsonl_filename):
    """Creates dictionary matching prompt and response."""
    return_dict = {}
    with open(input_jsonl_filename, "r") as f:
        for l in f:
            example = json.loads(l)
            # Strip leading and trailing whitespace from prompt to handle mismatches
            prompt_key = example["prompt"].strip()
            return_dict[prompt_key] = example["response"]
    return return_dict


def is_valid_arabic_text(text: str, allowed_english_percentage: float = 0.05) -> bool:
    all_letters_pattern = r'\p{L}+'
    arabic_pattern = (
        r'^[\u0600-\u06FF\u0750-\u077F'
        r'\u08A0-\u08FF\uFB50-\uFDFF'
        r'\uFE70-\uFEFF]+$'
    )
    english_pattern = r'^[a-zA-Z]+$'
    letter_sequences = regex.findall(all_letters_pattern, text)
    if not letter_sequences:
        return False
    total_words = len(letter_sequences)
    arabic_word_count = 0
    english_word_count = 0
    for seq in letter_sequences:
        if regex.fullmatch(arabic_pattern, seq):
            arabic_word_count += 1
        elif regex.fullmatch(english_pattern, seq):
            english_word_count += 1
        else:
            return False
    if english_word_count / total_words > allowed_english_percentage:
        return False
    return arabic_word_count > 0

def is_valid_english_text(text: str) -> bool:
    arabic_punctuation = "،؛؟"
    if any(char in arabic_punctuation for char in text):
        return False
    arabic_letters_pattern = (
        r'[\u0600-\u06FF'
        r'\u0750-\u077F'
        r'\u08A0-\u08FF'
        r'\uFB50-\uFDFF'
        r'\uFE70-\uFEEF]'
    )
    if re.search(arabic_letters_pattern, text):
        return False
    rejected_scripts = [
        r'[\u0590-\u05FF]', r'[\u0400-\u04FF]', r'[\u4E00-\u9FFF]',
        r'[\u3040-\u309F]', r'[\u30A0-\u30FF]', r'[\uAC00-\uD7AF]',
    ]
    for pat in rejected_scripts:
        if re.search(pat, text):
            return False
    return True

def is_valid_ar_en_text(text: str) -> bool:
    arabic_blocks = (
        r'\u0600-\u06FF'
        r'\u0750-\u077F'
        r'\u08A0-\u08FF'
        r'\uFB50-\uFDFF'
        r'\uFE70-\uFEFF'
        r'\u2080-\u2089'
    )
    allowed_letters_pattern = r'[A-Za-z' + arabic_blocks + r']+'
    if not regex.search(allowed_letters_pattern, text):
        return False
    for seq in regex.findall(r'\p{L}+', text):
        if not regex.fullmatch(allowed_letters_pattern, seq):
            return False
    return True

def has_repeated_sentences(response: str, max_repeats: int = 2) -> bool:
    sentences = [s.strip() for s in re.split(r'[.!?]', response) if s.strip()]
    for i in range(len(sentences) - max_repeats):
        if len(sentences[i].split()) < 3:
            continue
        if all(sentences[i] == sentences[i + j] for j in range(max_repeats + 1)):
            return True
    return False

def has_repeated_words(response: str, min_repeats: int = 7) -> bool:
    pattern = re.compile(r'\b[0-9A-Za-z\u0621-\u064A]+\b')
    words = pattern.findall(response)
    count = 1
    for prev, curr in zip(words, words[1:]):
        if curr == prev:
            count += 1
            if count >= min_repeats:
                return True
        else:
            count = 1
    return False

def has_consecutive_repeated_ngrams(response: str, min_n: int = 5) -> bool:
    text = re.sub(r'[^\w\s]', '', response)
    words = re.findall(r'\b\w+\b', text)
    total = len(words)
    if total < 3 * min_n:
        return False
    max_n = min(total // 3, 60)  # Limit max_n to 60 for performance
    for n in range(min_n, max_n + 1):
        for i in range(total - 3 * n + 1):
            base = tuple(words[i : i + n])
            count = 1
            j = i + n
            while j + n <= total and tuple(words[j : j + n]) == base:
                count += 1
                j += n
            if count >= 3:
                return True
    return False



def is_correct_language(response: str, lang: List[str]) -> bool:
    lang_set = set(lang)
    if not lang_set:
        return True
    if lang_set == {"ar", "en"}:
        return is_valid_ar_en_text(response)
    single = next(iter(lang_set))
    if single == "ar":
        return is_valid_arabic_text(response)
    if single == "en":
        return is_valid_english_text(response)
    raise ValueError(f"Unsupported languages: {lang}")


def test_language_check(inp, prompt_to_response, languages=None):
    # — if the dataset’s lang key is "" (empty), skip language validity checks
    #   but still test for repeated words/sentences/ngrams
    if inp.lang == "":
        raw = prompt_to_response[inp.prompt.strip()]
        response = clean_for_english(raw)

        # strip out code fences and punctuation just like below
        if "P.P.S." in response:
            response = response.split("P.P.S.")[0]
        response = re.sub(r'^```(?:\w*)\n?', '', response)
        response = re.sub(r'\n?```$', '', response)
        response = re.sub(r'[{}\[\]:,"]', '', response)
        response = re.sub(r'[₀₁₂₃₄₅₆₇₈₉`*]', '', response)

        # compute repetition diagnostics
        repeated_words = has_repeated_words(response)
        repeated_sentences = has_repeated_sentences(response)
        repeated_5_to_12_grams = has_consecutive_repeated_ngrams(response)

        # pass if no repetitions
        pass_lang_check = not (repeated_words or repeated_sentences or repeated_5_to_12_grams)

        return LanguageCheckExample(
            prompt=inp.prompt.strip(),
            response=raw,
            pass_language_check=pass_lang_check,
            valid_en=True,
            valid_ar=True,
            valid_mixed=True,
            repeated_words=repeated_words,
            repeated_sentences=repeated_sentences,
            repeated_5_to_12_grams=repeated_5_to_12_grams,
        )

    # coerce any bare string into a list
    if isinstance(languages, str):
        languages = [languages]
    if languages is None:
        languages = ["en"]

    raw = prompt_to_response[inp.prompt.strip()]
    response = clean_for_english(raw)

    if "P.P.S." in response:
        response = response.split("P.P.S.")[0]
    response = re.sub(r'^```(?:\w*)\n?', '', response)
    response = re.sub(r'\n?```$', '', response)
    response = re.sub(r'[{}\[\]:,"]', '', response)
    response = re.sub(r'[₀₁₂₃₄₅₆₇₈₉`*]', '', response)

    valid_en = is_valid_english_text(response)
    valid_ar = is_valid_arabic_text(response)
    valid_mixed = is_valid_ar_en_text(response)

    repeated_words = has_repeated_words(response)
    repeated_sentences = has_repeated_sentences(response)
    repeated_5_to_12_grams = has_consecutive_repeated_ngrams(response)

    pass_lang_check = is_correct_language(response, languages)
    if pass_lang_check and (repeated_words or repeated_sentences or repeated_5_to_12_grams):
        pass_lang_check = False

    return LanguageCheckExample(
        prompt=inp.prompt.strip(),
        response=raw,
        pass_language_check=pass_lang_check,
        valid_en=valid_en,
        valid_ar=valid_ar,
        valid_mixed=valid_mixed,
        repeated_words=repeated_words,
        repeated_sentences=repeated_sentences,
        repeated_5_to_12_grams=repeated_5_to_12_grams,
    )



def test_instruction_following_strict_with_language_check(
    inp,
    prompt_to_response,
    language_check_outputs
):
    raw = prompt_to_response[inp.prompt.strip()]
    response = clean_for_english(raw)

    instruction_list = inp.instruction_id_list
    is_following_list = []
    for idx, instr_id in enumerate(instruction_list):
        cls = instructions_registry.INSTRUCTION_DICT[instr_id]
        inst = cls(instr_id)
        inst.build_description(**inp.kwargs[idx])
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=inp.prompt)
        is_following_list.append(bool(response.strip() and inst.check_following(response)))

    lang_check = next((lc for lc in language_check_outputs if lc.prompt == inp.prompt.strip()), None)
    if not (lang_check and lang_check.pass_language_check):
        is_following_list = [False] * len(is_following_list)

    return OutputExample(
        instruction_id_list=instruction_list,
        prompt=inp.prompt.strip(),
        response=raw,
        follow_all_instructions=all(is_following_list),
        follow_instruction_list=is_following_list,
    )


def print_report(outputs):
    prompt_total = sum(1 for _ in outputs)
    prompt_correct = sum(all(o.follow_instruction_list) for o in outputs)
    instr_total = sum(len(o.follow_instruction_list) for o in outputs)
    instr_correct = sum(sum(o.follow_instruction_list) for o in outputs)

    print(f"prompt-level: {prompt_correct/prompt_total:.3f}")
    print(f"instruction-level: {instr_correct/instr_total:.3f}")

def print_language_check_report(outputs):
    total = len(outputs)
    correct = sum(o.pass_language_check for o in outputs)
    print(f"Language-check accuracy: {correct/total:.3f} ({correct}/{total})")

def print_strict_with_lang_report(outputs):
    prompt_total = len(outputs)
    prompt_correct = sum(all(o.follow_instruction_list) for o in outputs)
    instr_total = sum(len(o.follow_instruction_list) for o in outputs)
    instr_correct = sum(sum(o.follow_instruction_list) for o in outputs)
    print(f"strict_with_lang prompt-level: {prompt_correct/prompt_total:.3f}")
    print(f"strict_with_lang instruction-level: {instr_correct/instr_total:.3f}")

    
def test_instruction_following_strict_no_lang(inp, prompt_to_response):
    """Strict instruction following, ignoring any language-check failures."""
    raw = prompt_to_response[inp.prompt.strip()]
    response = clean_for_english(raw)

    # build the per-instruction pass/fail list exactly as before
    is_following_list = []
    for idx, instr_id in enumerate(inp.instruction_id_list):
        cls = instructions_registry.INSTRUCTION_DICT[instr_id]
        inst = cls(instr_id)
        inst.build_description(**inp.kwargs[idx])
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=inp.prompt)
        is_following_list.append(bool(response.strip() and inst.check_following(response)))

    return OutputExample(
        instruction_id_list=inp.instruction_id_list,
        prompt=inp.prompt.strip(),
        response=raw,
        follow_all_instructions=all(is_following_list),
        follow_instruction_list=is_following_list,
    )

def main(argv):
    # Validate CLI args
    if len(argv) > 1:
        raise app.UsageError("Too many command-line arguments.")

    # Ensure output directory exists
    os.makedirs(_OUTPUT_DIR.value, exist_ok=True)

    # Load inputs and model outputs
    inputs = read_prompt_list(_INPUT_DATA.value)
    prompt_to_response = read_prompt_to_response_dict(_INPUT_RESPONSE_DATA.value)

    # 1) Language-check report
    logging.info("Generating eval_results_language_check...")
    lang_outputs = [
        test_language_check(inp, prompt_to_response, inp.lang or ["en"])
        for inp in inputs
    ]
    out_lang = os.path.join(_OUTPUT_DIR.value, "eval_results_language_check.jsonl")
    write_outputs(out_lang, lang_outputs)
    print("=" * 64)
    print(f"{out_lang} Language Check Scores:")
    print_language_check_report(lang_outputs)

    # 2) Strict evaluation WITH language gating
    logging.info("Generating eval_results_strict_with_lang...")
    strict_outputs = [
        test_instruction_following_strict_with_language_check(
            inp, prompt_to_response, lang_outputs
        )
        for inp in inputs
    ]
    out_strict = os.path.join(_OUTPUT_DIR.value, "eval_results_strict_with_lang.jsonl")
    write_outputs(out_strict, strict_outputs)
    print("=" * 64)
    print(f"{out_strict} Strict with Language Check Scores:")
    print_strict_with_lang_report(strict_outputs)

    # 3) Strict evaluation WITHOUT language gating
    logging.info("Generating eval_results_strict_no_lang...")
    strict_no_lang = [
        test_instruction_following_strict_no_lang(inp, prompt_to_response)
        for inp in inputs
    ]
    out_no_lang = os.path.join(_OUTPUT_DIR.value, "eval_results_strict_no_lang.jsonl")
    write_outputs(out_no_lang, strict_no_lang)
    print("=" * 64)
    print(f"{out_no_lang} Strict (no language check) Scores:")
    print_report(strict_no_lang)

if __name__ == "__main__":
    app.run(main)

if __name__ == "__main__":
    app.run(main)
