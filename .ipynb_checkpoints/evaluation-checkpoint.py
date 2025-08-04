import collections
import dataclasses
import json
import os
import regex as re
import regex
from typing import Dict, Optional, Sequence, Union, List
from collections import defaultdict
import unicodedata

from absl import app
from absl import flags
from absl import logging

import instructions_registry

ARABIC_PUNCTUATION = "،؛؟…"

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
    lang: Optional[List[str]] = None  # <--- Add this field



@dataclasses.dataclass
class OutputExample:
    instruction_id_list: List[str]
    prompt: str
    response: str
    follow_all_instructions: bool
    follow_instruction_list: List[bool]


@dataclasses.dataclass
class LanguageCheckExample:
    """Holds the results for language check."""
    prompt: str
    response: str
    pass_language_check: bool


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
            return_dict[example["prompt"]] = example["response"]
    return return_dict

def remove_accents(text: str) -> str:
    """
    Normalize text to NFKD form and drop all combining marks (accents).
    """
    nkfd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nkfd if not unicodedata.combining(c))


def test_instruction_following_strict(
    inp,
    prompt_to_response,
):
    """Tests response to see if instructions are followed."""
    response = prompt_to_response[inp.prompt]
    instruction_list = inp.instruction_id_list
    is_following_list = []

    for index, instruction_id in enumerate(instruction_list):
        instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)

        instruction.build_description(**inp.kwargs[index])
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=inp.prompt)

        if response.strip() and instruction.check_following(response):
            is_following_list.append(True)
        else:
            is_following_list.append(False)

    return OutputExample(
        instruction_id_list=inp.instruction_id_list,
        prompt=inp.prompt,
        response=response,
        follow_all_instructions=all(is_following_list),
        follow_instruction_list=is_following_list,
    )

def test_instruction_following_loose(
    inp,
    prompt_to_response,
):
    """Tests response for an upper bound for following instructions."""
    response = prompt_to_response[inp.prompt]
    r = response.split("\n")
    response_remove_first = "\n".join(r[1:]).strip()
    response_remove_last = "\n".join(r[:-1]).strip()
    response_remove_both = "\n".join(r[1:-1]).strip()
    revised_response = response.replace("*", "")
    revised_response_remove_first = response_remove_first.replace("*", "")
    revised_response_remove_last = response_remove_last.replace("*", "")
    revised_response_remove_both = response_remove_both.replace("*", "")

    all_responses = [
        response,
        revised_response,
        response_remove_first,
        response_remove_last,
        response_remove_both,
        revised_response_remove_first,
        revised_response_remove_last,
        revised_response_remove_both,
    ]
    instruction_list = inp.instruction_id_list
    is_following_list = []

    for index, instruction_id in enumerate(instruction_list):
        instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)

        instruction.build_description(**inp.kwargs[index])
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=inp.prompt)

        is_following = False
        for r_ in all_responses:
            if r_.strip() and instruction.check_following(r_):
                is_following = True
                break

        is_following_list.append(is_following)

    return OutputExample(
        instruction_id_list=inp.instruction_id_list,
        prompt=inp.prompt,
        response=response,
        follow_all_instructions=all(is_following_list),
        follow_instruction_list=is_following_list,
    )

def print_report(outputs):
    """Prints a report on accuracy scores."""
    prompt_total = 0
    prompt_correct = 0
    instruction_total = 0
    instruction_correct = 0

    tier0_total = collections.defaultdict(int)
    tier0_correct = collections.defaultdict(int)

    tier1_total = collections.defaultdict(int)
    tier1_correct = collections.defaultdict(int)

    for example in outputs:
        follow_instruction_list = example.follow_instruction_list
        instruction_id_list = example.instruction_id_list

        prompt_total += 1
        if all(follow_instruction_list):
            prompt_correct += 1

        instruction_total += len(instruction_id_list)
        instruction_correct += sum(follow_instruction_list)

        for instruction_id, followed_or_not in zip(instruction_id_list, follow_instruction_list):
            instruction_id = instruction_id.split(":")[0]
            tier0_total[instruction_id] += 1
            if followed_or_not:
                tier0_correct[instruction_id] += 1

        for instruction_id, followed_or_not in zip(instruction_id_list, follow_instruction_list):
            tier1_total[instruction_id] += 1
            if followed_or_not:
                tier1_correct[instruction_id] += 1

    print(f"prompt-level: {prompt_correct / prompt_total}")
    print(f"instruction-level: {instruction_correct / instruction_total}")
    print()
    for instruction_id in sorted(tier0_total.keys()):
        accuracy = tier0_correct[instruction_id] / tier0_total[instruction_id]
        print(f"{instruction_id} {accuracy}")
    print()
    for instruction_id in sorted(tier1_total.keys()):
        accuracy = tier1_correct[instruction_id] / tier1_total[instruction_id]
        print(f"{instruction_id} {accuracy}")


def is_correct_language(response, lang):
    """
    If ["ar", "en"] is passed (in any order), the text can be purely Arabic,
    purely English, or a mixture of both.
    If only ["ar"], do the strict Arabic check.
    If only ["en"], do the strict English check.
    If some other combo is provided, raise an error (or handle as desired).
    """

    lang_set = set(lang)  

    if not lang_set:
        return True  # or False, your choice

    if lang_set == {"ar", "en"}:
        return is_valid_ar_en_text(response)

    if len(lang_set) == 1:
        single = list(lang_set)[0]
        if single == "ar":
            return is_valid_arabic_text(response)
        elif single == "en":
            return is_valid_english_text(response)
        else:
            raise ValueError(f"Unsupported single language: {single}")
    raise ValueError(f"Unsupported combination of languages: {lang}")
    
def remove_escape_codes(text: str) -> str:
    return re.sub(r"\\x[0-9A-Fa-f]{2}|\\u[0-9A-Fa-f]{4}|\\U[0-9A-Fa-f]{8}", "", text)

def is_valid_arabic_text(text: str, allowed_english_percentage: float = 0.05) -> bool:
    # if ',' in text or '?' in text:
    #     return False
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
    english_letters = r"[a-zA-Z]"
    digits = r"[0-9]"
    whitespace = r"[\s]"
    emoji_range = r"[\U0001F300-\U0001FAFF]"
    text = remove_accents(text)
    # text_no_punctuation = re.sub(r"[\p{P}\p{S}]", "", text, flags=re.UNICODE)
    text_no_punctuation = re.sub(r"[^\w\s]+", "", text)
    english_pattern_str = ("^(" + english_letters + "|" + whitespace + "|" + digits + "|" + emoji_range + ")*$")
    english_pattern = re.compile(english_pattern_str, flags=re.UNICODE)
    return bool(english_pattern.fullmatch(text_no_punctuation))

def is_valid_ar_en_text(text: str) -> bool:
    arabic_blocks = (
        r'\u0600-\u06FF'  # Basic Arabic
        r'\u0750-\u077F'  # Additional Arabic
        r'\u08A0-\u08FF'  # Arabic Extended-A
        r'\uFB50-\uFDFF'  # Arabic Presentation Forms-A
        r'\uFE70-\uFEFF'  # Arabic Presentation Forms-B
    )

    allowed_letters_pattern = r'[A-Za-z' + arabic_blocks + r']+'
    if not regex.search(allowed_letters_pattern, text):
        return False
    letter_sequences = regex.findall(r'\p{L}+', text)
    for seq in letter_sequences:
        if not regex.fullmatch(allowed_letters_pattern, seq):
            return False

    return True

def test_language_check(inp, prompt_to_response, languages=None):
    if languages is None:
        languages = ["en"]
    response = prompt_to_response[inp.prompt]
    pass_lang_check = is_correct_language(response, languages)
    if pass_lang_check:
        if (
            has_repeated_sentences(response) or 
            has_repeated_words(response) or
            has_consecutive_repeated_5_to_12_grams(response)  
        ):
            pass_lang_check = False
    ###
    return LanguageCheckExample(
        prompt=inp.prompt,
        response=response,
        pass_language_check=pass_lang_check
    )


def print_language_check_report(outputs):
    """
    Prints the fraction of responses that passed the language check.
    """
    total = len(outputs)
    correct = sum(o.pass_language_check for o in outputs)
    print(f"Language-check accuracy: {correct / total:.3f} ({correct}/{total})")


def test_instruction_following_strict_with_language_check(
    inp,
    prompt_to_response,
    language_check_outputs
):
    """Tests strict score with language check."""
    response = prompt_to_response[inp.prompt]
    instruction_list = inp.instruction_id_list
    is_following_list = []

    for index, instruction_id in enumerate(instruction_list):
        instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)

        instruction.build_description(**inp.kwargs[index])
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=inp.prompt)

        if response.strip() and instruction.check_following(response):
            is_following_list.append(True)
        else:
            is_following_list.append(False)
    lang_check = next((lc for lc in language_check_outputs if lc.prompt == inp.prompt), None)
    pass_lang_check = lang_check.pass_language_check if lang_check else False

    if not pass_lang_check:
        is_following_list = [False] * len(is_following_list)

    return OutputExample(
        instruction_id_list=inp.instruction_id_list,
        prompt=inp.prompt,
        response=response,
        follow_all_instructions=all(is_following_list),
        follow_instruction_list=is_following_list,
    )

def print_strict_with_lang_report(outputs):
    """Prints a report for strict_with_lang scores."""
    prompt_total = 0
    prompt_correct = 0
    instruction_total = 0
    instruction_correct = 0

    for example in outputs:
        follow_instruction_list = example.follow_instruction_list
        instruction_id_list = example.instruction_id_list

        prompt_total += 1
        if all(follow_instruction_list):
            prompt_correct += 1

        instruction_total += len(instruction_id_list)
        instruction_correct += sum(follow_instruction_list)

    print(f"strict_with_lang prompt-level: {prompt_correct / prompt_total}")
    print(f"strict_with_lang instruction-level: {instruction_correct / instruction_total}")


def has_repeated_sentences(response: str, max_repeats: int = 1) -> bool:
    """
    Checks if any sentence is repeated more than `max_repeats` times consecutively in the response.
    """
    sentences = re.split(r'[.!?]', response)  
    cleaned_sentences = [s.strip() for s in sentences if s.strip()] 
    for i in range(len(cleaned_sentences) - max_repeats):
        if all(cleaned_sentences[i] == cleaned_sentences[i + j] for j in range(max_repeats + 1)):
            return True
    return False

def has_repeated_words(response: str, max_repeats: int = 4) -> bool:
    pattern = re.compile(r'\b[\u0041-\u005A\u0061-\u007A\u0621-\u064A]+\b')
    words = pattern.findall(response)
    for i in range(len(words) - max_repeats):
        if all(words[i] == words[i + j] for j in range(max_repeats + 1)):
            return True
    return False
import re

def has_consecutive_repeated_5_to_12_grams(response: str) -> bool:
    pattern = re.compile(r'\b[\u0621-\u064A\u0041-\u005A\u0061-\u007A]+\b')
    matches = list(pattern.finditer(response))
    words = [m.group(0) for m in matches]
    starts = [m.start() for m in matches]
    ends   = [m.end()   for m in matches]
    for n in range(5, 13):
        if len(words) < 2*n:
            continue
        
        for i in range(len(words) - 2*n + 1):
            current_ngram = tuple(words[i : i + n])
            next_ngram    = tuple(words[i + n : i + 2*n])
            
            if current_ngram == next_ngram:
                gap_substring = response[ends[i + n - 1] : starts[i + n]]                
                if not re.search(r'[^\w\s]', gap_substring):
                    return True
    return False


def test_instruction_following_loose_with_language_check(
    inp,
    prompt_to_response,
    language_check_outputs
):
    """Tests loose score with language check."""
    response = prompt_to_response[inp.prompt]
    r = response.split("\n")
    response_remove_first = "\n".join(r[1:]).strip()
    response_remove_last = "\n".join(r[:-1]).strip()
    response_remove_both = "\n".join(r[1:-1]).strip()
    revised_response = response.replace("*", "")
    revised_response_remove_first = response_remove_first.replace("*", "")
    revised_response_remove_last = response_remove_last.replace("*", "")
    revised_response_remove_both = response_remove_both.replace("*", "")

    all_responses = [
        response,
        revised_response,
        response_remove_first,
        response_remove_last,
        response_remove_both,
        revised_response_remove_first,
        revised_response_remove_last,
        revised_response_remove_both,
    ]

    instruction_list = inp.instruction_id_list
    is_following_list = []

    for index, instruction_id in enumerate(instruction_list):
        instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)
        instruction.build_description(**inp.kwargs[index])
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=inp.prompt)

        is_following = False
        for r_ in all_responses:
            if r_.strip() and instruction.check_following(r_):
                is_following = True
                break
        is_following_list.append(is_following)

    lang_check = next((lc for lc in language_check_outputs if lc.prompt == inp.prompt), None)
    pass_lang_check = lang_check.pass_language_check if lang_check else False

    if not pass_lang_check:
        is_following_list = [False] * len(is_following_list)

    return OutputExample(
        instruction_id_list=inp.instruction_id_list,
        prompt=inp.prompt,
        response=response,
        follow_all_instructions=all(is_following_list),
        follow_instruction_list=is_following_list,
    )

def print_loose_with_lang_report(outputs):
    """Prints a report for loose_with_lang scores."""
    prompt_total = 0
    prompt_correct = 0
    instruction_total = 0
    instruction_correct = 0

    for example in outputs:
        follow_instruction_list = example.follow_instruction_list
        instruction_id_list = example.instruction_id_list

        prompt_total += 1
        if all(follow_instruction_list):
            prompt_correct += 1

        instruction_total += len(instruction_id_list)
        instruction_correct += sum(follow_instruction_list)

    print(f"loose_with_lang prompt-level: {prompt_correct / prompt_total}")
    print(f"loose_with_lang instruction-level: {instruction_correct / instruction_total}")


def main(argv):
    if len(argv) > 1:
        raise app.UsageError("Too many command-line arguments.")
    inputs = read_prompt_list(_INPUT_DATA.value)
    prompt_to_response = read_prompt_to_response_dict(_INPUT_RESPONSE_DATA.value)
    logging.info("Generating eval_results_language_check...")
    language_check_outputs = []
    for inp in inputs:
        language_check_outputs.append(
            test_language_check(inp, prompt_to_response, inp.lang or ["en"])
        )

    out_path_lang = os.path.join(_OUTPUT_DIR.value, "eval_results_language_check.jsonl")
    write_outputs(out_path_lang, language_check_outputs)
    logging.info("Generated: %s", out_path_lang)

    print("=" * 64)
    print(f"{out_path_lang} Language Check Scores:")
    print_language_check_report(language_check_outputs)
    logging.info("Generating eval_results_strict_with_lang...")
    strict_with_lang_outputs = []
    for inp in inputs:
        strict_with_lang_outputs.append(
            test_instruction_following_strict_with_language_check(
                inp, prompt_to_response, language_check_outputs
            )
        )
    out_path_strict_with_lang = os.path.join(
        _OUTPUT_DIR.value, "eval_results_strict_with_lang.jsonl"
    )
    write_outputs(out_path_strict_with_lang, strict_with_lang_outputs)
    logging.info("Generated: %s", out_path_strict_with_lang)
    print("=" * 64)
    print(f"{out_path_strict_with_lang} Strict with Language Check Scores:")
    print_strict_with_lang_report(strict_with_lang_outputs)


if __name__ == "__main__":
    app.run(main)
