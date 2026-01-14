import google.generativeai as genai
import os
from dotenv import load_dotenv

# 1. Load keys
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ Error: API Key not found in .env")
else:
    print(f"✅ Key found: {api_key[:5]}...")

    # 2. Configure
    genai.configure(api_key=api_key)

    # 3. List Models
    print("\n🔍 Scanning available models for your API key...")
    try:
        available_models = []
        for m in genai.list_models():
            # We only care about models that can generate text (content)
            if 'generateContent' in m.supported_generation_methods:
                print(f" - {m.name}")
                available_models.append(m.name)
        
        if not available_models:
            print("\n⚠️ No models found! Your API key might be invalid or region-locked.")
        else:
            print(f"\n✅ Found {len(available_models)} active models.")

    except Exception as e:
        print(f"\n❌ Error connecting to Google: {e}")