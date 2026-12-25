"""Verify the multi-provider client plumbing offline (no network). Stdlib only.
Run: python3 run_client_test.py
"""
import sys
from src.models.client import (make_client, OfflineStubClient, OpenAIClient,
                               AnthropicClient, GeminiClient, ModelClient)

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else:    failed += 1; print(f"  FAIL  {name}  {detail}")


print("== factory builds the right client types ==")
check("stub", isinstance(make_client("stub"), OfflineStubClient))
check("openai", isinstance(make_client("openai:gpt-4o-mini"), OpenAIClient))
check("anthropic", isinstance(make_client("anthropic:claude-haiku-4-5"), AnthropicClient))
check("gemini", isinstance(make_client("gemini:gemini-2.0-flash"), GeminiClient))
c = make_client("compat:llama-3.1-8b@https://example.com/v1")
check("compat -> OpenAIClient with base_url",
      isinstance(c, OpenAIClient) and c.base_url == "https://example.com/v1", c.base_url)
try:
    make_client("bogus:x"); check("unknown spec rejected", False)
except ValueError:
    check("unknown spec rejected", True)

print("== base n-loop calls _single n times ==")
class CountingClient(ModelClient):
    def __init__(self): self.n = 0
    def _single(self, system, user, temperature=0.0):
        self.n += 1
        return f"ans{self.n}"
cc = CountingClient()
out = cc.complete("sys", "user", temperature=0.7, n=5)
check("returns n results", len(out) == 5, out)
check("_single called n times", cc.n == 5, cc.n)
check("results distinct (sampling)", len(set(out)) == 5, out)

print("== provider clients construct without importing SDKs (lazy) ==")
# construction must not require the SDK installed; only calling does.
check("AnthropicClient constructs", AnthropicClient(model="x").model == "x")
check("GeminiClient constructs", GeminiClient(model="y").model == "y")
check("OpenAIClient base_url stored", OpenAIClient(model="z", base_url="u").base_url == "u")

print("== stub still scriptable (used by signal tests) ==")
s = OfflineStubClient(scripted=[["A", "B", "A"]])
check("scripted response returned", s.complete("s", "u", n=3) == ["A", "B", "A"])
check("default after script exhausted", s.complete("s", "u", n=2) == ["0.0", "0.0"])

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
