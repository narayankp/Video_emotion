# src/web_viewer.py
"""
Simple web interface to view your emotion detection results
Works with your existing output files!

Usage:
  python src/web_viewer.py
  Then open: http://localhost:5000
"""

from flask import Flask, render_template_string, request, jsonify, send_file
import pandas as pd
import os
import glob

app = Flask(__name__)

# HTML Template
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Emotion Timestamp Viewer</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        .container {
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        }
        h1 {
            color: #667eea;
            text-align: center;
        }
        .section {
            margin: 20px 0;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 10px;
        }
        .emotion-buttons {
            display: flex;
            gap: 20px;
            justify-content: center;
            margin: 20px 0;
        }
        .emotion-btn {
            padding: 15px 40px;
            font-size: 18px;
            font-weight: bold;
            border: none;
            border-radius: 10px;
            cursor: pointer;
            color: white;
            transition: transform 0.2s;
        }
        .emotion-btn:hover {
            transform: scale(1.05);
        }
        .happy-btn { background: #2ecc71; }
        .sad-btn { background: #3498db; }
        .video-container {
            margin: 20px 0;
            text-align: center;
        }
        video {
            width: 100%;
            max-width: 800px;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        .timeline {
            max-height: 400px;
            overflow-y: auto;
            margin: 20px 0;
        }
        .timeline-item {
            padding: 15px;
            margin: 10px 0;
            background: white;
            border-left: 5px solid #667eea;
            border-radius: 5px;
            cursor: pointer;
            transition: all 0.3s;
        }
        .timeline-item:hover {
            background: #e8f0ff;
            transform: translateX(5px);
        }
        .timestamp {
            font-weight: bold;
            color: #667eea;
            font-size: 18px;
        }
        .stats {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            margin: 20px 0;
        }
        .stat-card {
            background: white;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }
        .stat-value {
            font-size: 36px;
            font-weight: bold;
            color: #667eea;
        }
        .stat-label {
            color: #666;
            margin-top: 10px;
        }
        select {
            padding: 10px;
            font-size: 16px;
            border-radius: 5px;
            border: 2px solid #667eea;
            width: 100%;
            max-width: 400px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎭 Emotion Timestamp Viewer</h1>
        
        <div class="section">
            <h2>📁 Select Results</h2>
            <select id="csvSelect" onchange="loadResults()">
                <option value="">-- Select a CSV file --</option>
                {% for csv in csv_files %}
                <option value="{{ csv }}">{{ csv }}</option>
                {% endfor %}
            </select>
        </div>
        
        <div class="section" id="statsSection" style="display:none;">
            <h2>📊 Statistics</h2>
            <div class="stats">
                <div class="stat-card">
                    <div class="stat-value" id="totalFrames">0</div>
                    <div class="stat-label">Total Frames</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="happyCount">0</div>
                    <div class="stat-label">😊 Happy Moments</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="sadCount">0</div>
                    <div class="stat-label">😢 Sad Moments</div>
                </div>
            </div>
        </div>
        
        <div class="section" id="emotionSection" style="display:none;">
            <h2>🔍 Query Emotions</h2>
            <div class="emotion-buttons">
                <button class="emotion-btn happy-btn" onclick="queryEmotion('happy')">
                    😊 Show Happy Moments
                </button>
                <button class="emotion-btn sad-btn" onclick="queryEmotion('sad')">
                    😢 Show Sad Moments
                </button>
            </div>
        </div>
        
        <div class="video-container" id="videoSection" style="display:none;">
            <video id="videoPlayer" controls></video>
        </div>
        
        <div class="section" id="timelineSection" style="display:none;">
            <h2 id="timelineTitle">⏱️ Timeline</h2>
            <div class="timeline" id="timeline"></div>
        </div>
    </div>

    <script>
        let currentCsv = '';
        let currentData = null;
        
        async function loadResults() {
            const select = document.getElementById('csvSelect');
            currentCsv = select.value;
            
            if (!currentCsv) return;
            
            const response = await fetch(`/load_csv?csv=${encodeURIComponent(currentCsv)}`);
            currentData = await response.json();
            
            // Show stats
            document.getElementById('totalFrames').textContent = currentData.total_frames;
            document.getElementById('happyCount').textContent = currentData.happy_count;
            document.getElementById('sadCount').textContent = currentData.sad_count;
            document.getElementById('statsSection').style.display = 'block';
            document.getElementById('emotionSection').style.display = 'block';
            
            // Load video
            const videoFile = currentCsv.replace('_summary.csv', '.mp4');
            document.getElementById('videoPlayer').src = `/video?path=${encodeURIComponent(videoFile)}`;
            document.getElementById('videoSection').style.display = 'block';
        }
        
        async function queryEmotion(emotion) {
            if (!currentCsv) return;
            
            const response = await fetch(`/query?csv=${encodeURIComponent(currentCsv)}&emotion=${emotion}`);
            const data = await response.json();
            
            const timeline = document.getElementById('timeline');
            const title = document.getElementById('timelineTitle');
            
            const icon = emotion === 'happy' ? '😊' : '😢';
            title.textContent = `⏱️ ${icon} ${emotion.toUpperCase()} - ${data.moments.length} moment(s)`;
            
            timeline.innerHTML = '';
            
            if (data.moments.length === 0) {
                timeline.innerHTML = '<p style="text-align:center;color:#666;">No moments found</p>';
                document.getElementById('timelineSection').style.display = 'block';
                return;
            }
            
            data.moments.forEach((moment, idx) => {
                const div = document.createElement('div');
                div.className = 'timeline-item';
                div.innerHTML = `
                    <span class="timestamp">${moment.timestamp}</span>
                    <span style="margin-left: 20px; color: #666;">
                        Frame ${moment.frame} | ${moment.time_sec.toFixed(2)}s
                    </span>
                `;
                div.onclick = () => {
                    document.getElementById('videoPlayer').currentTime = moment.time_sec;
                    document.getElementById('videoPlayer').play();
                    window.scrollTo({top: document.getElementById('videoSection').offsetTop - 20, behavior: 'smooth'});
                };
                timeline.appendChild(div);
            });
            
            document.getElementById('timelineSection').style.display = 'block';
        }
    </script>
</body>
</html>
'''


def format_timestamp(seconds):
    """Convert seconds to HH:MM:SS format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


@app.route('/')
def index():
    # Find all CSV files in outputs
    csv_files = []
    for file in glob.glob('outputs/*_summary.csv'):
        csv_files.append(os.path.basename(file))
    
    return render_template_string(HTML_TEMPLATE, csv_files=csv_files)


@app.route('/load_csv')
def load_csv():
    csv_path = request.args.get('csv')
    full_path = os.path.join('outputs', csv_path)
    
    if not os.path.exists(full_path):
        return jsonify({'error': 'File not found'}), 404
    
    df = pd.read_csv(full_path)
    
    return jsonify({
        'total_frames': len(df),
        'happy_count': len(df[df['main_label'] == 'happy']),
        'sad_count': len(df[df['main_label'] == 'sad'])
    })


@app.route('/query')
def query():
    csv_path = request.args.get('csv')
    emotion = request.args.get('emotion')
    
    full_path = os.path.join('outputs', csv_path)
    
    if not os.path.exists(full_path):
        return jsonify({'error': 'File not found'}), 404
    
    df = pd.read_csv(full_path)
    emotion_df = df[df['main_label'] == emotion.lower()]
    
    moments = []
    for _, row in emotion_df.iterrows():
        moments.append({
            'frame': int(row['frame']),
            'time_sec': float(row['time_sec']),
            'timestamp': format_timestamp(row['time_sec'])
        })
    
    return jsonify({
        'emotion': emotion,
        'count': len(moments),
        'moments': moments
    })


@app.route('/video')
def video():
    video_path = request.args.get('path')
    full_path = os.path.join('outputs', video_path)
    
    if not os.path.exists(full_path):
        return "Video not found", 404
    
    return send_file(full_path, mimetype='video/mp4')


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Starting Emotion Timestamp Viewer")
    print("="*60)
    print("\n📂 Looking for CSV files in: outputs/")
    print("🌐 Open in browser: http://localhost:5000")
    print("\nPress Ctrl+C to stop\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)