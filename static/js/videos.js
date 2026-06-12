function loadVideos() {
  var page = document.getElementById('page-videos');
  page.innerHTML = '<div class="card"><div class="upload-zone" id="upload-zone"><div style="font-size:48px;margin-bottom:12px;">📤</div><p style="font-size:16px;color:#555;">拖拽视频文件到此处，或点击上传</p><p style="font-size:12px;color:#999;margin-top:8px;">支持 mp4, mov, avi, mkv, flv | 最大 2GB</p><input type="file" id="file-input" accept="video/*" style="display:none"></div></div><div class="card"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;"><h3>视频列表</h3><select id="status-filter" onchange="loadVideoList()" style="padding:6px 12px;border-radius:6px;border:1px solid #ddd;"><option value="">全部状态</option><option value="ready">已完成</option><option value="processing">处理中</option><option value="error">失败</option></select></div><div id="video-list-container" class="video-list"><div class="loading">加载中...</div></div></div>';

  setupUpload();
  loadVideoList();
}

function setupUpload() {
  var zone = document.getElementById('upload-zone');
  var input = document.getElementById('file-input');
  if (!zone || !input) return;

  zone.addEventListener('click', function() { input.click(); });
  zone.addEventListener('dragover', function(e) { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', function() { zone.classList.remove('dragover'); });
  zone.addEventListener('drop', function(e) { e.preventDefault(); zone.classList.remove('dragover'); if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]); });
  input.addEventListener('change', function() { if (input.files[0]) uploadFile(input.files[0]); });
}

async function uploadFile(file) {
  var formData = new FormData();
  formData.append('file', file);
  formData.append('title', file.name);
  showToast('上传中...', 'success');
  try {
    var res = await fetch(API_BASE + '/videos/upload', { method: 'POST', body: formData });
    if (!res.ok) throw new Error((await res.json()).detail || 'Upload failed');
    showToast('上传成功，AI 分析中...', 'success');
    loadVideoList();
  } catch (e) {
    showToast('上传失败: ' + e.message, 'error');
  }
}

async function loadVideoList() {
  var container = document.getElementById('video-list-container');
  if (!container) return;
  var statusFilter = document.getElementById('status-filter');
  var status = statusFilter ? statusFilter.value : '';
  var params = new URLSearchParams({ page: '1', page_size: '50' });
  if (status) params.set('status', status);

  try {
    var res = await fetch(API_BASE + '/videos?' + params);
    var data = await res.json();
    if (!data.items || data.items.length === 0) {
      container.innerHTML = '<div class="empty">暂无视频，上传一个开始吧 📹</div>';
      return;
    }
    container.innerHTML = data.items.map(function(v) {
      var processBtn = '';
      if (v.status === 'ready') {
        processBtn = '<button class="btn btn-primary" onclick="reprocessText(' + v.id + ')" style="font-size:12px;padding:4px 10px;background:#6c5ce7;" title="重新 ASR + 文本向量化">📝 补文本</button>'
          + '<button class="btn btn-primary" onclick="reprocessVisual(' + v.id + ')" style="font-size:12px;padding:4px 10px;background:#00b894;" title="重新视频片段提取 + 视觉向量化">🎬 补视觉</button>';
      } else if (v.status !== 'processing') {
        processBtn = '<button class="btn btn-primary" onclick="processVideo(' + v.id + ')" style="font-size:12px;padding:4px 10px;">AI 处理</button>';
      }
      var audioBtn = v.audio_path
        ? '<button class="btn btn-primary" onclick="playVideoAudio(' + v.id + ')" style="font-size:12px;padding:4px 10px;background:#6c5ce7;">🎵 音频</button>'
        : '';
      return '<div class="video-item"><div class="info"><div class="name">' + (v.title || v.original_filename) + '</div><div class="meta">' + formatTime(v.duration) + ' · ' + formatSize(v.file_size) + ' · ' + (v.resolution || '未知分辨率') + '</div></div><div style="display:flex;align-items:center;gap:8px;">' + statusBadge(v.status) + '<button class="btn btn-primary" onclick="playOriginalVideo(' + v.id + ')" style="font-size:12px;padding:4px 10px;">▶ 播放</button>' + audioBtn + processBtn + '<button class="btn btn-secondary" onclick="deleteVideo(' + v.id + ')" style="font-size:12px;padding:4px 10px;">删除</button></div></div>';
    }).join('');
  } catch (e) {
    container.innerHTML = '<div class="empty">加载失败: ' + e.message + '</div>';
  }
}

async function deleteVideo(id) {
  if (!confirm('确定删除该视频及其所有切片吗？')) return;
  try {
    await fetch(API_BASE + '/videos/' + id, { method: 'DELETE' });
    showToast('已删除', 'success');
    loadVideoList();
  } catch (e) {
    showToast('删除失败', 'error');
  }
}

function playOriginalVideo(id) {
  var url = API_BASE + '/videos/' + id + '/stream';
  var win = window.open('', '_blank');
  win.document.write('<html><head><title>播放视频</title></head><body style="margin:0;background:#000;display:flex;align-items:center;justify-content:center;min-height:100vh;"><video controls autoplay style="max-width:100%;max-height:100vh;" src="' + url + '"></video></body></html>');
}

function playVideoAudio(id) {
  var url = API_BASE + '/videos/' + id + '/audio';
  var win = window.open('', '_blank');
  win.document.write('<html><head><title>播放音频</title></head><body style="margin:0;background:#111;display:flex;align-items:center;justify-content:center;min-height:100vh;flex-direction:column;"><h3 style="color:#ccc;">原始音频 (WAV)</h3><audio controls autoplay style="width:500px;max-width:90%;" src="' + url + '"></audio><br><a href="' + url + '" download style="color:#4fc3f7;text-decoration:none;">⬇ 下载音频</a></body></html>');
}

async function processVideo(id) {
  try {
    var res = await fetch(API_BASE + '/videos/' + id + '/process', { method: 'POST' });
    if (!res.ok) throw new Error((await res.json()).detail || 'Failed');
    showToast('AI 处理任务已提交', 'success');
    loadVideoList();
  } catch (e) {
    showToast('提交处理失败: ' + e.message, 'error');
  }
}

async function reprocessText(id) {
  if (!confirm('将重新执行 ASR + 文本向量化，覆盖旧数据，确定继续？')) return;
  try {
    showToast('文本补偿处理中...', 'success');
    var res = await fetch(API_BASE + '/videos/' + id + '/reprocess/text', { method: 'POST' });
    if (!res.ok) throw new Error((await res.json()).detail || 'Failed');
    var data = await res.json();
    showToast('文本补偿完成: ' + data.segments + ' 段', 'success');
    loadVideoList();
  } catch (e) {
    showToast('文本补偿失败: ' + e.message, 'error');
  }
}

async function reprocessVisual(id) {
  if (!confirm('将重新提取视频片段 + 视觉向量化，覆盖旧数据，确定继续？')) return;
  try {
    showToast('视觉补偿处理中...', 'success');
    var res = await fetch(API_BASE + '/videos/' + id + '/reprocess/visual', { method: 'POST' });
    if (!res.ok) throw new Error((await res.json()).detail || 'Failed');
    var data = await res.json();
    showToast('视觉补偿完成: ' + data.segments + ' 段', 'success');
    loadVideoList();
  } catch (e) {
    showToast('视觉补偿失败: ' + e.message, 'error');
  }
}

// 页面首次加载时初始化视频列表
loadVideos();
