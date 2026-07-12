"""
The full pipeline: multi-tool routing (router.py) + verification (verifier.py).

This is the "final" entry point demonstrating the complete architecture:
  question -> route to SQL or ML tool -> generate answer -> verify answer
  against the underlying data -> correct if needed -> show everything
  transparently, including when and why a correction happened.
"""

from router import answer_business_question
from verifier import verify

if __name__ == "__main__":
    print("Verified Multi-tool Business Analyst Agent — ask questions, type 'quit' to exit.\n")
    conversation_history = []

    while True:
        q = input("Ask a business question (or 'quit'): ").strip()
        if q.lower() in ("quit", "exit"):
            break
        if not q:
            continue

        result = answer_business_question(q, conversation_history=conversation_history)
        result = verify(result)

        print(f"\n[Routed to: {result['tool_used'].upper()} tool]")
        if result["tool_used"] == "predict":
            print(f"Extracted inputs: {result['params']}")
            print(f"Model output: {result['prediction']}")

        if result["verification_issues"]:
            print(f"\n⚠️  VERIFIER FLAGGED {len(result['verification_issues'])} ISSUE(S):")
            for issue in result["verification_issues"]:
                print(f"  - {issue}")
            print(f"\nOriginal answer (before correction):\n{result['original_answer']}")
            print(f"\n✅ Corrected answer:")
        else:
            print("\n✅ Verifier found no issues.")

        print("\n" + "=" * 60)
        print("FINAL ANSWER")
        print("=" * 60)
        print(result["answer"])
        print()

        conversation_history.append({"question": q, "answer": result["answer"]})
