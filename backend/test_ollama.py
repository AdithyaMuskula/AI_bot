import requests
import json

def test_ollama():
    base_url = "http://localhost:11434"
    
    # 1. Check if server is running
    try:
        response = requests.get(f"{base_url}")
        if response.status_code == 200:
            print("✅ Ollama server is running!")
        else:
            print(f"⚠️ Ollama server reachable but returned status: {response.status_code}")
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to Ollama server at http://localhost:11434. Is it running?")
        return

    # 2. Check for models
    try:
        response = requests.get(f"{base_url}/api/tags")
        if response.status_code == 200:
            models = response.json().get('models', [])
            model_names = [m['name'] for m in models]
            print(f"Found models: {model_names}")
            
            if any("llama3" in name for name in model_names):
                print("✅ Llama3 model found!")
            else:
                print("❌ Llama3 model NOT found in list. Please run 'ollama pull llama3'")
        else:
            print("❌ Failed to list models.")
    except Exception as e:
        print(f"❌ Error listing models: {e}")

if __name__ == "__main__":
    test_ollama()
