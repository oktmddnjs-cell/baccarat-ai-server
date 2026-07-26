from flask import Flask, request, jsonify
import ai_core

app = Flask(__name__)

VALID_KEYS = {
    "KEY-2024-0001": "user1"
}

@app.route('/test')
def test():
    return {"status": "ok"}

# ★ GET과 POST 모두 지원
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        data = request.json
        key = data.get('subscription_key', '')
        symbol = data.get('symbol', '')
    else:  # GET
        key = request.args.get('subscription_key', '')
        symbol = request.args.get('symbol', '')

    if key not in VALID_KEYS:
        return jsonify({"error": "invalid key"}), 403

    ai_core.process_new_symbol(symbol)

    return jsonify({
        'pick_text': ai_core.gui_state['pick_text'],
        'stat_text': ai_core.gui_state['stat_text'],
        'live_text': ai_core.gui_state['live_text']
    })

@app.route('/reset', methods=['GET', 'POST'])
def reset():
    if request.method == 'POST':
        data = request.json
        key = data.get('subscription_key', '')
    else:
        key = request.args.get('subscription_key', '')

    if key not in VALID_KEYS:
        return jsonify({"error": "invalid key"}), 403

    ai_core.live.clear()
    ai_core.pick_stats = {'total': 0, 'hits': 0, 'cur_streak': 0, 'max_streak': 0}
    ai_core.stop_betting = False
    ai_core.recovery_mode = False
    ai_core.update_gui_labels()
    return jsonify({"message": "reset ok"})

if __name__ == '__main__':
    app.run()
