from fastapi import FastAPI
import uvicorn

app = FastAPI()

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.get("/chat_test/{message}")
def chat_test_endpoint(message: str):
    from src.oreo.chat_test import chat_test
    response = chat_test(message)
    return {"response": response}

def run_server(host: str = '127.0.0.1', port: int = 8000):
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)