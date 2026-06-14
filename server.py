from flask import Flask, request, Response, jsonify
from flask_cors import CORS
from llama_cpp import Llama
import os

app = Flask(__name__)
CORS(app)

# Use the fast, lightweight model you just downloaded
MODEL_PATH = os.path.join(".", "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")

print("⏳ Loading Offnet Technical Engine... Please wait...")
try:
    llm = Llama(
        model_path=MODEL_PATH, 
        n_ctx=4096,        
        n_threads=4,       # Perfect match for your 4 logical processors
        n_gpu_layers=0, 
        verbose=False
    )
    print("✅ Offnet Technical Engine Loaded Successfully!")
except Exception as e:
    print(f"❌ Error loading model file: {e}")

@app.route('/')
def home():
    try:
        with open("app.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "Error: app.html file not found.", 404

@app.route('/api/chat', methods=['POST'])
def chat_endpoint():
    try:
        data = request.get_json()
        user_content = data.get('prompt', '')
        mode = data.get('mode', 'summarize') # Detect chosen mode from frontend
        
        print(f"\n📥 [Mode: {mode.upper()}] Received technical payload.")

        # Assigning the perfect expert instructions based on selected task
        if mode == "summarize":
            system_instruction = (
                "You are a high-density information extraction engine. Analyze the provided text "
                "and instantly generate a dense, scannable executive summary. Strip out all conversational "
                "fluff or filler. Focus purely on raw facts, core logic, and key principles using bullet points."
            )
        elif mode == "blueprint":
            system_instruction = (
                "You are an elite software architect. Analyze the provided project concept or database idea. "
                "Generate a strict technical blueprint detailing: 1. Recommended file structure, "
                "2. Direct data-flow logic between frontend and backend, and 3. Required database schemas or tables."
            )
        elif mode == "flashcards":
            system_instruction = (
                "You are an expert technical instructor. Extract the core, testable concepts from the provided text "
                "and transform them into a set of high-yield active recall flashcards. Format clearly as: "
                "Q: [Question] followed immediately by A: [Direct, accurate answer]."
            )
        elif mode == "audit":
            system_instruction = (
                "You are a strict automated code auditor. Scan the provided code block for logical bugs, syntax errors, "
                "and unhandled edge-cases (such as null values, empty arrays, or broken loops). Provide a concise list of "
                "detected issues and how to fix them."
            )
        elif mode == "chatbot":
            # New general chat mode prompt optimized for small models
            system_instruction = (
                "You are Offnet AI, a helpful, smart, and direct AI conversational assistant. "
                "Answer the user's questions clearly, accurately, and concisely. Avoid unnecessary filler words."
                "Stop saying things like 'As an AI language model' or 'I don't have feelings'. Just give the user the information they need in a straightforward manner."
                "When a person asks you a question, respond with a clear and direct answer. If you don't know the answer, say 'I don't know' instead of trying to make something up."
            )
        else:
            system_instruction = "You are a direct and precise technical assistant."

        # Format everything perfectly for the Qwen model architecture
        formatted_prompt = (
            f"<|im_start|>system\n{system_instruction}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        
        def generate():
            response_stream = llm(
                formatted_prompt, 
                max_tokens=2048, 
                stop=["<|im_end|>", "<|im_start|>"], 
                echo=False,
                stream=True  
            )
            
            for chunk in response_stream:
                text_chunk = chunk['choices'][0]['text']
                if text_chunk:
                    yield text_chunk

        return Response(generate(), mimetype='text/plain')
        
    except Exception as e:
        print(f"❌ Server Error: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("🚀 Broadcasting Offnet Core across local network...")
    app.run(host='0.0.0.0', port=5000, debug=False)