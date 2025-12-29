# test_api.py - MINIMAL WORKING VERSION
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"status": "server is running"}

@app.get("/ui", response_class=HTMLResponse)
def simple_ui():
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Test Page</title>
    </head>
    <body>
        <h1>Test Page Loaded!</h1>
        <p>If you see this, FastAPI is working.</p>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting TEST server on port 8002...")
    uvicorn.run(app, host="127.0.0.1", port=8002)