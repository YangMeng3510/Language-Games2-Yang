#!/usr/bin/env python3
"""
Hugging Face Spaces 启动脚本
"""
import os
import json
import re
import time

import requests
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__, static_folder='.')
app.config['JSON_AS_ASCII'] = False

REPLICATE_API_URL = "https://api.replicate.com/v1/predictions"
REPLICATE_API_KEY = os.getenv("REPLICATE_API_KEY", "")
LLAVA_MODEL_VERSION = "4e54701f8a47d2be1b994e2cf0adbf414baf4778e1f4ffcd94c5d3b921f395e"


@app.route('/')
def serve_index():
    return send_from_directory('.', 'index.html')


@app.route('/analyze', methods=['POST'])
def analyze_image():
    try:
        if not REPLICATE_API_KEY:
            return jsonify({'error': 'Server missing REPLICATE_API_KEY'}), 500

        data = request.json or {}
        image_base64 = data.get('image')
        if not image_base64:
            return jsonify({'error': 'No image provided'}), 400

        prompt = """Analyze this image for over-interpretation patterns.
Return ONLY valid JSON (no markdown) with this schema:
{
  "baseline": "neutral description of visible elements",
  "warning": "critical analysis of over-interpretation or problematic aspects",
  "annotations": [{"x": 0, "y": 0, "width": 0, "height": 0, "label": "brief label"}]
}
Coordinates are percentages in range 0-100. If uncertain, use an empty annotations array.
"""

        headers = {
            'Authorization': f'Token {REPLICATE_API_KEY}',
            'Content-Type': 'application/json'
        }
        payload = {
            'version': LLAVA_MODEL_VERSION,
            'input': {
                'image': image_base64,
                'prompt': prompt
            }
        }

        create_resp = requests.post(REPLICATE_API_URL, json=payload, headers=headers, timeout=20)
        if create_resp.status_code != 201:
            return jsonify({'error': f'Replicate create error: {create_resp.status_code}', 'detail': create_resp.text[:500]}), 500

        prediction = create_resp.json()
        prediction_id = prediction.get('id')
        if not prediction_id:
            return jsonify({'error': 'Replicate did not return prediction id'}), 500

        max_attempts = 120
        result = prediction
        attempt = 0
        while attempt < max_attempts:
            status = result.get('status')
            if status == 'succeeded':
                break
            if status == 'failed':
                return jsonify({'error': f"Prediction failed: {result.get('error', 'unknown')}"}), 500

            time.sleep(1)
            status_resp = requests.get(
                f"{REPLICATE_API_URL}/{prediction_id}",
                headers={'Authorization': f'Token {REPLICATE_API_KEY}'},
                timeout=20
            )
            if status_resp.status_code != 200:
                return jsonify({'error': f'Status check failed: {status_resp.status_code}', 'detail': status_resp.text[:500]}), 500
            result = status_resp.json()
            attempt += 1

        if result.get('status') != 'succeeded':
            return jsonify({'error': 'Prediction timeout'}), 500

        output = result.get('output', [])
        if isinstance(output, list):
            analysis_text = ''.join(str(item) for item in output)
        elif isinstance(output, str):
            analysis_text = output
        else:
            analysis_text = json.dumps(output, ensure_ascii=False)

        json_match = re.search(r'\{[\s\S]*\}', analysis_text)
        if json_match:
            try:
                analysis = json.loads(json_match.group())
                if not isinstance(analysis.get('annotations'), list):
                    analysis['annotations'] = []
                if not analysis.get('baseline'):
                    analysis['baseline'] = analysis_text[:260] if analysis_text else 'No baseline from model.'
                if not analysis.get('warning'):
                    analysis['warning'] = 'Model response parsed with missing warning field.'
                return jsonify(analysis)
            except json.JSONDecodeError:
                pass

        return jsonify({
            'baseline': analysis_text[:260] if analysis_text else 'No textual output from model.',
            'warning': 'Model output is not valid JSON; showing excerpt.',
            'annotations': []
        })

    except Exception as exc:
        return jsonify({'error': f'Server error: {str(exc)}'}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 7860))
    app.run(host='0.0.0.0', port=port, debug=False)
