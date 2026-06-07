from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

app = FastAPI(title="Smart Coach AI API")

lora_path = "/content/drive/MyDrive/lora_model/lora_model" 
model_id = "unsloth/llama-3-8b-bnb-4bit"

print("⏳ جاري سحب العقل الذكي من الدرايف...")

tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, 
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

base_model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    quantization_config=bnb_config, 
    device_map="auto"
)
model = PeftModel.from_pretrained(base_model, lora_path)

print("✅ السيرفر جاهز للعمل بكامل طاقته على كرت الشاشة!")

alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
تصرف كمدرب شخصي ذكي. قم بإنشاء خطة أسبوعية مخصصة بناءً على ملف المستخدم.

### Input:
{}

### Response:
"""

class UserProfile(BaseModel):
    goal: str
    activity_level: str
    weight: float
    allergies: str = ""

@app.post("/generate-plan")
def generate_plan(user: UserProfile):
    print(f"\n📩 طلب جديد: الهدف {user.goal}, الوزن {user.weight}")
    user_input = f"الهدف: {user.goal}، مواصفات المستخدم: {user.activity_level}, Weight: {user.weight}kg"
    prompt = alpaca_prompt.format(user_input)
    
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    
    # 🔥 التعديل السحري هنا: إجبار الذكاء الاصطناعي على الإبداع وعدم التكرار
    outputs = model.generate(
        **inputs, 
        max_new_tokens=1024, 
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id, # يمنع رسائل الخطأ
        do_sample=True,      # السماح بالابتكار بدلاً من التكرار
        temperature=0.7,     # درجة الإبداع (0.7 ممتازة للمحتوى الرياضي)
        top_p=0.9,           # تنويع المصطلحات
        repetition_penalty=1.1 # عقوبة صارمة على تكرار الكلام
    )
    
    result = tokenizer.batch_decode(outputs)[0]
    
    # تنظيف الرد من أي أكواد خاصة بـ Llama 3
    final_plan = result.split("### Response:")[-1].strip().replace("<|end_of_text|>", "").replace("<|eot_id|>", "")
    
    print("✅ تم إرسال الخطة بنجاح!")
    return {
        "status": "success",
        "plan": final_plan
    }
