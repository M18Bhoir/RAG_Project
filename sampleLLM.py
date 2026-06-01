from langchain_community.chat_models import ChatOllama

# Initialize local model
llm = ChatOllama(
    model="llama3"
)

# Send prompt
response = llm.invoke("Hi, how are you?")

# Print response
print(response.content)