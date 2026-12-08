import inspect

# 1. Extractor override is present in the loaded module
from src.agents.nodes import _extract_tool_args
src = inspect.getsource(_extract_tool_args)
assert "m_car" in src, "❌ Fix 1 NOT applied to _extract_tool_args"
assert "licence_type\"] = \"permanent\"" in src or '"licence_type"] = "permanent"' in src, \
    "❌ Override line missing"
print("OK  extractor override present")

# 2. ANSWER_PROMPT has the never-refuse rule
from config.prompts import ANSWER_PROMPT
tmpl = ANSWER_PROMPT.template.lower()
assert "never" in tmpl and "refuse" in tmpl, "❌ ANSWER_PROMPT not updated"
print("OK  ANSWER_PROMPT updated")

# 3. Direct tool call returns 1980 for the fixed args
from src.tools import fee_calculator
r = fee_calculator(service="driving_license", province="punjab",
                   vehicle="car", licence_type="permanent", validity_years=1)
assert r["ok"] and r["total"] == 1980, f"❌ Tool returned {r}"
print(f"OK  tool total = {r['total']} (breakdown: {[x['item'] for x in r['breakdown']]})")

# 4. Extractor against the actual case-4 query
args = _extract_tool_args(
    "What documents do I need for a Punjab learner permit, "
    "and what is the total fee for a 1-year car licence?",
    "fee_calculator",
)
print(f"\nExtracted args: {args}")
assert args.get("licence_type") == "permanent", \
    f"❌ licence_type is {args.get('licence_type')!r}, expected 'permanent'"
assert args.get("validity_years") == 1, \
    f"❌ validity_years is {args.get('validity_years')!r}, expected 1"
print("OK  extractor produces permanent + validity_years=1")