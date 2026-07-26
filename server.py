# server.py - Flask 서버 (Pydroid3에서 실행)
from flask import Flask, request, jsonify
import datetime
import ai_core

app = Flask(__name__)

# 구독 키 목록 (필요할 때마다 추가)
VALID_KEYS = {
    "KEY-2024-0001": {"expiry": "2026-12-31", "name": "user1"},
    "KEY-2024-0002": {"expiry": "2026-12-31", "name": "user2"},
}

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    key = data.get('subscription_key')
    symbol = data.get('symbol')

    if key not in VALID_KEYS:
        return jsonify({"error": "invalid key"}), 403
    if datetime.date.today() > datetime.date.fromisoformat(VALID_KEYS[key]['expiry']):
        return jsonify({"error": "expired"}), 403

    # AI 예측 실행
    ai_core.process_new_symbol(symbol)

    return jsonify({
        'pick_text': ai_core.gui_state['pick_text'],
        'stat_text': ai_core.gui_state['stat_text'],
        'live_text': ai_core.gui_state['live_text']
    })

@app.route('/test')
def test():
    return {"status": "ok"}
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
