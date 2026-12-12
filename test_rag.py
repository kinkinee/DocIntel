from services.rag_pipeline import ask_question

question = input("\nAsk DocIntel a question: ")

result = ask_question(question, top_k=3)

print("\nDOCINTEL ANSWER")
print("------------------------------")

print(result["answer"])

print("\nSOURCE REFERENCES")
print("------------------------------")

for source in result["sources"]:

    print("Source:", source["source"])
    print("File:", source["filename"])
    print("Page:", source["page_number"])
    print("Distance:", source["distance"])