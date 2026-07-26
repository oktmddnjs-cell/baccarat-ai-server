from flask import Flask, request, jsonify
import ai_core

app = Flask(__name__)

# 구독 키 검증 (임시)
VALID_KEYS = {
    "KEY-2024-0001": "user1"
}

@app.route('/test')
def test():
    return {"status": "ok"}

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    key = data.get('subscription_key', '')
    symbol = data.get('symbol', '')

    # 구독 키 확인
    if key not in VALID_KEYS:
        return jsonify({"error": "invalid key"}), 403

    # AI 예측 실행
    ai_core.process_new_symbol(symbol)

    # 결과 반환
    return jsonify({
        'pick_text': ai_core.gui_state['pick_text'],
        'stat_text': ai_core.gui_state['stat_text'],
        'live_text': ai_core.gui_state['live_text']
    })

@app.route('/reset', methods=['POST'])
def reset():
    data = request.json
    key = data.get('subscription_key', '')
    if key not in VALID_KEYS:
        return jsonify({"error": "invalid key"}), 403

    # 상태 초기화
    ai_core.live.clear()
    ai_core.pick_stats = {'total': 0, 'hits': 0, 'cur_streak': 0, 'max_streak': 0}
    ai_core.stop_betting = False
    ai_core.recovery_mode = False
    ai_core.update_gui_labels()
    return jsonify({"message": "reset ok"})

if __name__ == '__main__':
    app.run()
