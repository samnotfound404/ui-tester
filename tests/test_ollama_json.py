from samsung_ui_agent.oracle.ollama import parse_json_object


def test_parse_json_object_strips_qwen_thinking_block():
    parsed = parse_json_object('<think>maybe</think>{"candidate_id":"c001","confidence":0.8}')
    assert parsed["candidate_id"] == "c001"
    assert parsed["confidence"] == 0.8


def test_parse_json_object_finds_embedded_object():
    parsed = parse_json_object('answer: {"candidate_id":"c002","reason":"open"} done')
    assert parsed["candidate_id"] == "c002"
