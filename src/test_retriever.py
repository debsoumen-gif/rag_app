from src.retriever import Retriever

def main():
    r = Retriever()

    query = "What is the story of Rama and Sita?"
    print(f"\nQuery: {query}\n")

    results = r.search(query)

    if not results:
        print("No results found.")
        return

    for i, c in enumerate(results):
        print("--------------------------------------------------")
        print(f"Rank: {i+1}")
        print(f"Teacher: {c.teacher}")
        print(f"Work: {c.work}")
        print(f"Location: {c.location}")
        print(f"Quality Score: {c.quality_score}")
        print(f"Rerank Score: {c.score}")
        print(f"Text: {c.text[:300]}...")
        print("--------------------------------------------------\n")

if __name__ == "__main__":
    main()
