from services.embedding_service import generate_embedding

# Sample document text
text = """
The company generated a revenue of
50 crore rupees during the financial year 2025.
"""
# Generate document embedding
vector = generate_embedding(text)
print("Embedding generated successfully!")
print("Vector dimensions:", len(vector))
print("First 10 values:", vector[:10])

# Generate question embedding
question = "What was the company's revenue in 2025?"
query_vector = generate_embedding(
    question,
    is_query=True
)
print("\nQuestion embedding generated!")
print("Question vector dimensions:", len(query_vector))
