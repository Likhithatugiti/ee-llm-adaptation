import json, collections, sys

path = sys.argv[1] if len(sys.argv) > 1 else "data/test.jsonl"
items = [json.loads(l) for l in open(path, encoding="utf-8")]
need = {"id", "topic", "type", "question", "answer"}
ids, qs = set(), set()
for it in items:
    assert need <= it.keys(), f"missing fields in {it.get('id')}"
    assert it["id"] not in ids, f"duplicate id {it['id']}"
    assert it["type"] in ("numeric", "mcq"), it["id"]
    if it["type"] == "numeric":
        float(it["answer"])
    else:
        assert it["answer"] in "ABCD" and len(it["answer"]) == 1, it["id"]
    ids.add(it["id"])
    k = " ".join(it["question"].lower().split())
    assert k not in qs, f"duplicate question {it['id']}"
    qs.add(k)

print(len(items), "questions")
print("by topic:", dict(collections.Counter(i["topic"] for i in items).most_common()))
print("by type:", dict(collections.Counter(i["type"] for i in items)))
print("by paper:", dict(collections.Counter("_".join(i.get("source", "unknown").split("_")[:3]) for i in items).most_common()))