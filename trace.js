import {FilesetResolver,FaceLandmarker,ImageSegmenter} from './vendor/vision_bundle.mjs';
let ready;
async function load(){const fs=await FilesetResolver.forVisionTasks('./vendor/wasm');
return Promise.all([FaceLandmarker.createFromOptions(fs,{baseOptions:{modelAssetPath:'./models/face_landmarker.task'},runningMode:'IMAGE',numFaces:2}),
ImageSegmenter.createFromOptions(fs,{baseOptions:{modelAssetPath:'./models/selfie_multiclass_256x256.tflite'},runningMode:'IMAGE',outputCategoryMask:true,outputConfidenceMasks:false})])}
const D8=[[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]];
function outlines(f,W,H,min){const seen=new Uint8Array(W*H),on=(x,y)=>x>=0&&y>=0&&x<W&&y<H&&f(x,y),out=[];
for(let y=0;y<H;y++)for(let x=0;x<W;x++){if(seen[y*W+x]||!on(x,y)||on(x-1,y))continue;let cx=x,cy=y,b=4,area=0;const p=[];
for(let n=0;n<20000;n++){seen[cy*W+cx]=1;p.push([cx,cy]);let k=1;while(k<9&&!on(cx+D8[(b+k)%8][0],cy+D8[(b+k)%8][1]))k++;if(k>8)break;const d=(b+k)%8;area+=cx*D8[d][1]-cy*D8[d][0];cx+=D8[d][0];cy+=D8[d][1];b=(d+4)%8;if(cx==x&&cy==y)break}
if(Math.abs(area/2)>min)out.push({area:Math.abs(area),p:p.map((_,i)=>{let a=0,c=0;for(let j=-6;j<=6;j++){const q=p[(i+j+p.length*13)%p.length];a+=q[0];c+=q[1]}return[a/13,c/13]})})}
return out.sort((a,b)=>b.area-a.area).map(o=>o.p)}
function runs(p,keep,least){const out=[];let cur=[];for(const q of [...p,null]){if(q&&keep(q))cur.push(q);else{if(cur.length>=least)out.push(cur);cur=[]}}return out}
window.tracePhoto=async img=>{const[face,seg]=await(ready||=load());
const k=Math.min(1,1600/Math.max(img.width,img.height)),W=Math.round(img.width*k),H=Math.round(img.height*k),cv=document.createElement('canvas');cv.width=W;cv.height=H;const g=cv.getContext('2d');g.drawImage(img,0,0,W,H);
const res=face.detect(cv);if(!res.faceLandmarks.length)return null;const L=res.faceLandmarks[0].map(p=>[p.x*W,p.y*H]);
const out=seg.segment(cv),lab=out.categoryMask.getAsUint8Array().slice(),mW=out.categoryMask.width,mH=out.categoryMask.height;out.close();
const at=(x,y)=>{const mx=Math.max(0,Math.min(mW-1,Math.round(x* mW/W))),my=Math.max(0,Math.min(mH-1,Math.round(y*mH/H)));return lab[my*mW+mx]};
const near=(c,[x,y],r)=>[[0,0],...D8].some(([a,b])=>at(x+a*r,y+b*r)==c||at(x+a*r/2,y+b*r/2)==c);
const S=[],add=(p,wt=1,c,col)=>{const s=p.filter((_,i)=>wt!=1&&wt!=.7||i%3==0||i==p.length-1);s.wt=wt;s.c=c;if(col)s.col=col;S.push(s)},ids=s=>s.split(' ').map(i=>L[i]);
runs(ids("10 338 297 332 284 251 389 356 454 323 361 288 397 365 379 378 400 377 152 148 176 149 150 136 172 58 132 93 234 127 162 21 54 103 67 109 10"),p=>at(...p)!=1,3).forEach(p=>add(p,1.01));
for(const[s,w]of[["263 249 390 373 374 380 381 382 362 398 384 385 386 387 388 466 263",3],["33 7 163 144 145 153 154 155 133 173 157 158 159 160 161 246 33",3],["70 63 105 66 107 55 65 52 53 46 70",2],["336 296 334 293 300 276 283 282 295 285 336",2],["193 122 196 174 198 129 98 97 2 326 327",2],["61 146 91 181 84 17 314 405 321 375 291 409 270 269 267 0 37 39 40 185 61",3],["61 78 191 80 81 82 13 312 311 310 415 308 291",3],["168 6 197 195 5",2],["417 351 419 399 412",2],["6 351",2],["4 1 275",1],["4 45 220",1],["1 5 275",1],["45 220 440",1],["98 97 326 327 2 97",2],["168 417 285 295 282 283 276 300 293 334 296 336 9 107 66 105 63 70 46 53 52 65 55 193 168",1]])add(ids(s),w);
const lift=Math.hypot(L[454][0]-L[234][0],L[454][1]-L[234][1])*.012;for(const s of['246 161 160 159 158 157 173','466 388 387 386 385 384 398'])add(ids(s).map(([x,y])=>[x,y-lift]),2);
for(const c of[468,473]){const r=[1,2,3,4].reduce((a,i)=>a+Math.hypot(L[c+i][0]-L[c][0],L[c+i][1]-L[c][1])/4,0);add(Array.from({length:25},(_,i)=>[L[c][0]+r*Math.cos(i*Math.PI/12),L[c][1]+r*Math.sin(i*Math.PI/12)]),3)}
for(const c of[468,473])add(Array.from({length:13},(_,i)=>[L[c][0]+lift*Math.cos(i*Math.PI/6),L[c][1]+lift*Math.sin(i*Math.PI/6)]),3);
const inside=([x,y])=>x>8&&y>8&&x<W-9&&y<H-9;
for(const p of outlines((x,y)=>at(x,y)==1,W,H,1500))runs(p,inside,20).forEach(s=>add(s));
for(const p of outlines((x,y)=>at(x,y)>0,W,H,1500))runs(p,q=>inside(q)&&!near(1,q,8),20).forEach(s=>add(s));
for(const p of outlines((x,y)=>at(x,y)==4,W,H,1500))runs(p,q=>near(2,q,7),30).forEach(s=>add(s));
const px=g.getImageData(0,0,W,H).data,lumAt=(x,y)=>{x=Math.max(0,Math.min(W-1,x|0));y=Math.max(0,Math.min(H-1,y|0));const i=(y*W+x)*4;return .299*px[i]+.587*px[i+1]+.114*px[i+2]};
const colAt=(x,y)=>{x=Math.max(0,Math.min(W-1,x|0));y=Math.max(0,Math.min(H-1,y|0));const i=(y*W+x)*4,r=px[i],g0=px[i+1],b=px[i+2],m=.08;return `#${[r,g0,b].map(v=>Math.max(0,Math.min(255,Math.round(v*(1-m)+((v+m*255)/(1+m))*m))).toString(16).padStart(2,'0')).join('')}`};
const z=520/Math.max(W,H),w=Math.round(W*z),ht=Math.round(H*z),sm=document.createElement('canvas');sm.width=w;sm.height=ht;const sg=sm.getContext('2d');sg.drawImage(cv,0,0,w,ht);
const q=sg.getImageData(0,0,w,ht).data,hr=(x,y)=>at(x/z,y/z)==1,hair=(x,y)=>at(x/z,y/z)==4,skin=(x,y)=>at(x/z,y/z)==2,subj=(x,y)=>at(x/z,y/z)>0;
const gray=new Float32Array(w*ht).fill(128),v=[];for(let y=0;y<ht;y++)for(let x=0;x<w;x++)if(subj(x,y))v.push(q[(y*w+x)*4]*.299+q[(y*w+x)*4+1]*.587+q[(y*w+x)*4+2]*.114);
v.sort((a,b)=>a-b);const lo=v[v.length*.01|0]??0,hi=v[v.length*.99|0]??255;
for(let y=0;y<ht;y++)for(let x=0;x<w;x++){const i=(y*w+x)*4;gray[y*w+x]=Math.max(0,Math.min(255,((q[i]*.299+q[i+1]*.587+q[i+2]*.114)-lo)*255/(hi-lo||1)))}
// hair: strands that follow the local grain; where it is too dark to tell, they fall downwards
const n=w*ht,blur=a=>{for(const[dx,dy]of[[1,0],[0,1]]){const o=a.slice();for(let y=0;y<ht;y++)for(let x=0;x<w;x++){let t=0;for(let i=-6;i<=6;i++)t+=o[Math.max(0,Math.min(ht-1,y+i*dy))*w+Math.max(0,Math.min(w-1,x+i*dx))];a[y*w+x]=t/13}}return a};
const xx=new Float32Array(n),yy=xx.slice(),xy=xx.slice(),mag=new Float32Array(n);for(let y=1;y<ht-1;y++)for(let x=1;x<w-1;x++){const i=y*w+x,gx=gray[i+1]-gray[i-1],gy=gray[i+w]-gray[i-w];if(subj(x-1,y)||subj(x+1,y)||subj(x,y-1)||subj(x,y+1)){xx[i]=gx*gx;yy[i]=gy*gy;xy[i]=gx*gy;mag[i]=Math.hypot(gx,gy)}}
blur(xx);blur(yy);blur(xy);
const deep=(x,y)=>[[0,0],...D8].every(([a,b])=>hr(x+a*5,y+b*5)),used=[],strands=[];
for(let y=6;y<ht;y+=8)for(let x=6;x<w;x+=8){if(!deep(x,y)||used.some(p=>Math.hypot(p[0]-x,p[1]-y)<14))continue;
const half=sign=>{const out=[];let px=x,py=y,dx=0,dy=sign;for(let s=0;s<50;s++){const i=(py|0)*w+(px|0),t=.5*Math.atan2(2*xy[i],xx[i]+60-yy[i])+Math.PI/2;let ux=Math.cos(t),uy=Math.sin(t),d=ux*dx+uy*dy;if(d<0){ux=-ux;uy=-uy;d=-d}if(d<.65&&s)break;dx=ux;dy=uy;px+=2*ux;py+=2*uy;if(!deep(px,py)||used.some(p=>Math.hypot(p[0]-px,p[1]-py)<10))break;out.push([px,py])}return out};
const s=[...half(-1).reverse(),[x,y],...half(1)];if(s.length>16){used.push(...s);strands.push(s)}}
strands.sort((a,b)=>b.length-a.length).slice(0,40).forEach(s=>add(s.map(([x,y])=>[x/z,y/z]),.5,2,colAt(s[(s.length/2)|0][0]/z,s[(s.length/2)|0][1]/z)));

// thin straps: narrow lines that run from the clothes up onto bare skin
const thin=(x,y)=>{if(x<12||x>W-13||at(x,y)<1)return false;const a=lumAt(x-10,y)-lumAt(x,y),b=lumAt(x+10,y)-lumAt(x,y);return a>28&&b>28},done=new Uint8Array(W*H);
for(let y=0;y<H;y++)for(let x=0;x<W;x++){if(done[y*W+x]||!thin(x,y))continue;done[y*W+x]=1;const c=[[x,y]];for(let i=0;i<c.length;i++){const[a,b]=c[i];for(let v=-3;v<=3;v++)for(let u=-3;u<=3;u++){const k=(b+v)*W+a+u;if(b+v<H&&b+v>=0&&!done[k]&&thin(a+u,b+v)){done[k]=1;c.push([a+u,b+v])}}}
const rows=new Map;for(const[a,b]of c)rows.set(b,[...(rows.get(b)||[]),a]);const l=[...rows].sort((a,b)=>a[0]-b[0]).map(([b,a])=>[a.reduce((s,q)=>s+q)/a.length,b]),xs=c.map(q=>q[0]),wide=Math.max(...xs)-Math.min(...xs);
if(l.length>H*.05&&l.length>wide*.8&&near(4,l.at(-1),22)&&near(2,l[0],16))add(l.filter((_,i)=>i%6==0),1,1,colAt(l[(l.length/2)|0][0],l[(l.length/2)|0][1]))}
// patterned clothes: find the minority tone, then draw each motif neatly as a flower or a dot
const tones=[];for(let y=0;y<H;y+=3)for(let x=0;x<W;x+=3)if(at(x,y)==4)tones.push(lumAt(x,y));
if(tones.length>300){let cut=128,best=0;for(let t=20;t<236;t+=4){const lo=tones.filter(v=>v<=t),f=lo.length/tones.length;if(!f||f==1)continue;const m=a=>a.reduce((s,v)=>s+v,0)/a.length,d=m(tones.filter(v=>v>t))-m(lo),score=f*(1-f)*d*d;if(score>best){best=score;cut=t}}
const frac=tones.filter(v=>v>cut).length/tones.length,light=frac<.5,on=(x,y)=>x>=0&&y>=0&&x<W&&y<H&&at(x,y)==4&&(lumAt(x,y)>cut)==light;
if(Math.min(frac,1-frac)>.04&&Math.sqrt(best/frac/(1-frac))>50){const dt=new Float32Array(W*H),get=(x,y)=>x<0||y<0||x>=W||y>=H?0:dt[y*W+x];
for(let y=0;y<H;y++)for(let x=0;x<W;x++)dt[y*W+x]=on(x,y)?Math.min(get(x-1,y),get(x,y-1))+1:0;
for(let y=H-1;y>=0;y--)for(let x=W-1;x>=0;x--)dt[y*W+x]=Math.min(dt[y*W+x],get(x+1,y)+1,get(x,y+1)+1);
const peaks=[];for(let y=0;y<H;y+=2)for(let x=0;x<W;x+=2)if(dt[y*W+x]>6)peaks.push([x,y,dt[y*W+x]]);
const got=[];for(const[x,y,d]of peaks.sort((a,b)=>b[2]-a[2])){const r=Math.min(d*1.8,W*.05);if(got.length<9&&!got.some(q=>Math.hypot(q[0]-x,q[1]-y)<(q[2]+r)*1.1))got.push([x,y,r])}
const all=outlines(on,W,H,W*W*.0003),small=all.filter(o=>{const xs=o.map(q=>q[0]);return Math.max(...xs)-Math.min(...xs)<W*.16}),size=l=>l.reduce((s,o)=>s+Math.abs(o.reduce((a,q,i)=>{const r=o[(i+1)%o.length];return a+q[0]*r[1]-r[0]*q[1]},0))/2,0);
if(small.length<9||size(small)<.6*size(all))outlines(on,W,H,400).slice(0,4).forEach(o=>add([...o,o[0]],.7,1,colAt(o[(o.length/2)|0][0],o[(o.length/2)|0][1])));else for(const[x,y,r]of got){const ring=(f,m=48)=>Array.from({length:m+1},(_,i)=>{const t=i/m*2*Math.PI,k=f(t)*r;return[x+k*Math.cos(t),y+k*Math.sin(t)]});
let flips=0,last=on(x+r*.8|0,y|0);ring(()=>.8,64).forEach(([a,b])=>{const v=on(a|0,b|0);if(v!=last)flips++;last=v});
const cc=colAt(x,y);if(flips>=6){add(ring(t=>.45+.55*Math.abs(Math.sin(4*t)),96),.7,1,cc);add(ring(()=>.25,16),.7,1,cc)}else add(ring(()=>.8,32),.7,1,cc)}}}
return S.filter(s=>s.length>2).map(s=>{const t=s.map(([x,y])=>[x*z+(450-W*z)/2,y*z+(450-H*z)/2]);t.wt=s.wt;t.c=s.c;if(s.col)t.col=s.col;return t})};
