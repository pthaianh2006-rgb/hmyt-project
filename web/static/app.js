const $ = id => document.getElementById(id);
let objectURL, ready=false, busy=false;
const status = (text,error=false) => { $('status').textContent=text; $('status').classList.toggle('error',error); };
function resetResult(){ $('result').hidden=true; $('empty').hidden=false; }
function choose(file){
  resetResult();
  if(objectURL) URL.revokeObjectURL(objectURL);
  if(!file){ $('preview').hidden=true; $('upload-prompt').hidden=false; $('file-row').hidden=true; return; }
  if(!['image/jpeg','image/png'].includes(file.type)||file.size>4*1024*1024){
    $('image').value=''; choose(null); status('Chọn PNG/JPEG không quá 4 MB.',true); return;
  }
  objectURL=URL.createObjectURL(file); $('preview').src=objectURL; $('preview').hidden=false;
  $('upload-prompt').hidden=true; $('file-row').hidden=false; $('file-name').textContent=file.name;
  status(ready?'Mô hình đã sẵn sàng.':'Đang chờ mô hình sẵn sàng.');
}
$('image').addEventListener('change',()=>choose($('image').files[0]));
$('clear').addEventListener('click',()=>{if(!busy)$('image').click();});
['dragenter','dragover'].forEach(evt=>$('dropzone').addEventListener(evt,e=>{e.preventDefault();if(!busy)$('dropzone').classList.add('drag');}));
['dragleave','drop'].forEach(evt=>$('dropzone').addEventListener(evt,e=>{e.preventDefault();$('dropzone').classList.remove('drag');}));
$('dropzone').addEventListener('drop',e=>{if(busy)return;const files=e.dataTransfer.files;if(files.length!==1){status('Mỗi lần chọn một ảnh.',true);return;}$('image').files=files;choose(files[0]);});
['age','sex','consent'].forEach(id=>$(id).addEventListener('change',resetResult));
async function check(){
  try{const r=await fetch('/api/status',{cache:'no-store'});const data=await r.json();ready=r.ok&&data.ready;
    $('run').disabled=!ready||busy;status(ready?'Mô hình final đã sẵn sàng.':'Server đang chuẩn bị mô hình. Vui lòng đợi rồi tải lại trang.',!ready);
  }catch{status('Chưa kết nối được server. Vui lòng thử tải lại trang.',true);}
}
$('predict-form').addEventListener('submit',async e=>{
  e.preventDefault(); if(!ready||busy)return; if(!$('predict-form').reportValidity())return;
  const file=$('image').files[0];if(!file){status('Hãy chọn ảnh X-quang.',true);return;}
  busy=true; $('run').disabled=true;['image','age','sex','consent','clear'].forEach(id=>$(id).disabled=true);
  resetResult(); status('Đang chạy hai nhánh ảnh và fusion trên CPU…'); $('run').firstElementChild.textContent='Đang phân tích…';
  try{
    const encoded=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(',')[1]);reader.onerror=reject;reader.readAsDataURL(file);});
    const age=Number($('age').value),sex=$('sex').value;
    const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:encoded,age,sex,consent:$('consent').checked}),signal:AbortSignal.timeout(120000)});
    const data=await r.json();if(!r.ok)throw Error(typeof data.detail==='string'?data.detail:'Không thể xử lý yêu cầu.');
    $('score').textContent=(data.score*100).toLocaleString('vi-VN',{minimumFractionDigits:1,maximumFractionDigits:1});
    $('threshold').textContent=(data.threshold*100).toLocaleString('vi-VN',{minimumFractionDigits:2,maximumFractionDigits:2})+'%';
    $('score-bar').style.width=(data.score*100)+'%';
    $('decision').textContent=data.above_threshold?'Điểm bằng hoặc trên ngưỡng nghiên cứu.':'Điểm dưới ngưỡng nghiên cứu.';
    $('input-summary').textContent=`${age} tuổi · ${sex==='F'?'Nữ (F)':'Nam (M)'}`;
    $('empty').hidden=true; $('result').hidden=false;status('Đã hoàn thành. Kết quả chỉ dùng cho nghiên cứu.');
  }catch(err){status(err.name==='TimeoutError'?'Server phản hồi chậm. Hãy thử lại sau.':err.message||'Mất kết nối server.',true);}
  finally{busy=false;$('run').disabled=!ready;['image','age','sex','consent','clear'].forEach(id=>$(id).disabled=false);$('run').firstElementChild.textContent='Chạy mô hình';}
});
check();
