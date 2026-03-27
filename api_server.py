#!/usr/bin/env python3
"""
简单的 Flask 代理服务器 - 处理 Hugging Face API 请求
"""
from flask import Flask, request, jsonify
import requests
import json
import base64
import os

app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False

# Hugging Face API 配置
HF_API_URL = "https://api-inference.huggingface.co/models/llava-hf/llava-1.5-7b-hf"
HF_API_KEY = os.getenv("HF_API_KEY", "")

@app.route('/analyze', methods=['POST'])
def analyze_image():
    """处理图像分析请求"""
    try:
        if not HF_API_KEY:
            return jsonify({'error': 'Server missing HF_API_KEY'}), 500

        data = request.json
        image_base64 = data.get('image')
        
        if not image_base64:
            return jsonify({'error': 'No image provided'}), 400
        
        prompt = """Analyze this image for over-interpretation patterns. Return ONLY a JSON object with no other text:
{
  "baseline": "neutral description of visible elements",
  "warning": "critical analysis of over-interpretation or problematic aspects",
  "annotations": [{"x": 20, "y": 20, "width": 30, "height": 40, "label": "brief label"}]
}"""
        
        # 调用 Hugging Face API
        headers = {
            'Authorization': f'Bearer {HF_API_KEY}',
            'Content-Type': 'application/json'
        }
        
        # 修复：确保是纯 base64，不带 data URL 前缀
        clean_base64 = image_base64.split(',')[-1] if ',' in image_base64 else image_base64
        
        payload = {
            'inputs': {
                'image': clean_base64,
                'text': prompt
            }
        }
        
        response = requests.post(HF_API_URL, json=payload, headers=headers, timeout=30)
        
        if response.status_code != 200:
            error_msg = response.text
            print(f"HF API Error: {response.status_code} - {error_msg}")
            return jsonify({'error': f'Hugging Face API error: {response.status_code}'}), 500
        
        response_data = response.json()
        print(f"HF API Response: {response_data}")
        
        # 提取生成的文本
        analysis_text = ''
        if isinstance(response_data, list) and len(response_data) > 0:
            analysis_text = response_data[0].get('generated_text', '')
        elif isinstance(response_data, dict):
            analysis_text = response_data.get('generated_text', '')
        
        # 尝试从响应中提取 JSON
        import re
        json_match = re.search(r'\{[\s\S]*\}', analysis_text)
        
        if json_match:
            try:
                analysis = json.loads(json_match.group())
                return jsonify(analysis)
            except json.JSONDecodeError:
                print(f"Failed to parse JSON: {json_match.group()}")
                # 返回默认响应
                return jsonify({
                    'baseline': 'Image analyzed',
                    'warning': 'Model response could not be fully parsed',
                    'annotations': [{'x': 20, 'y': 20, 'width': 30, 'height': 40, 'label': 'ANALYZED'}]
                })
        else:
            print(f"No JSON found in response: {analysis_text[:200]}")
            # 返回默认响应
            return jsonify({
                'baseline': 'Image analyzed',
                'warning': 'Model processing complete',
                'annotations': [{'x': 20, 'y': 20, 'width': 30, 'height': 40, 'label': 'ANALYZED'}]
            })
    
    except Exception as e:
        print(f"Server error: {str(e)}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health():
    """健康检查端点"""
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    print("🚀 Starting API server on http://localhost:5000")
    print("✅ Endpoints:")
    print("   - POST /analyze (image analysis)")
    print("   - GET  /health (health check)")
    app.run(debug=False, host='localhost', port=5000)
