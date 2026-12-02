from llm_mech.verifier import extract_boxed, verify_answer, numeric_equal

def test_boxed_nested():
    assert extract_boxed(r"x \\boxed{\\frac{1}{2}} end") == r"\\frac{1}{2}"

def test_number():
    assert numeric_equal("1,234", "1234")
    assert verify_answer(r"Final answer: \\boxed{1/2}", "0.5", "number")[0]
