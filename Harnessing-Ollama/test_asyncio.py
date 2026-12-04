import asyncio
from ollama import AsyncClient

async def main():
    client = AsyncClient()

    prompt = [{"role": "user", "content": "Explain async in one sentence."}]
    
    response = await client.chat(
        model="llama3.2",  # Replace with a model you have installed
        messages=prompt,
    )
    
    print(response["message"]["role"])
    print(response["message"]["content"])
    

asyncio.run(main())


