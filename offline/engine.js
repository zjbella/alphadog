// Runs inside a dedicated worker. Only the policy and value network is exported.
const P = 361, PASS = P
const around = Array.from({length:P}, (_,i) => [
  i>=19 ? i-19 : -1, i<342 ? i+19 : -1,
  i%19 ? i-1 : -1, i%19<18 ? i+1 : -1
].filter(j => j>=0))

function start(){
  return {cells:new Int8Array(P), turn:1, ply:0, passes:0, last:PASS, ko:-1}
}
function over(b){return b.passes>=2 || b.ply>=722}

// Reuse a single flood fill per connected group on each immutable board.
function groups(b){
  if(b.groups)return b.groups
  const out = Array(P)
  for(let i=0;i<P;i++){
    if(out[i])continue
    const color=b.cells[i], points=[i], border=new Set()
    const g={points,border}
    out[i]=g
    for(const j of points){
      for(const k of around[j]){
        if(b.cells[k]!==color)border.add(k)
        else if(!out[k]){points.push(k); out[k]=g}
      }
    }
    g.liberties=0
    for(const j of border)if(!b.cells[j])g.liberties++
  }
  b.groups=out
  return out
}
function score(b){
  const gs=groups(b)
  let s=-7.5
  for(let i=0;i<P;i++){
    if(b.cells[i]){s+=b.cells[i];continue}
    const g=gs[i]
    if(g.points[0]!==i)continue
    let black=false, white=false
    for(const j of g.border){
      if(b.cells[j]===1)black=true
      else white=true
    }
    s+=(Number(black)-Number(white))*g.points.length
  }
  return s
}
function move(b,a){
  const cells=b.cells.slice(), us=b.turn
  const next={cells,turn:-us,ply:b.ply+1,passes:0,last:a,ko:-1}
  if(a===PASS){next.passes=b.passes+1;return next}
  const gs=groups(b)
  cells[a]=us
  let taken=0, single=-1
  for(const j of around[a]){
    if(cells[j]===-us && gs[j].liberties===1){
      for(const k of gs[j].points){cells[k]=0;taken++;single=k}
    }
  }
  if(taken===1){
    const own=groups(next)[a]
    if(own.points.length===1 && own.liberties===1)next.ko=single
  }
  return next
}
function features(b){
  const x=new Float32Array(11*P), gs=groups(b), us=b.turn
  for(let i=0;i<P;i++){
    x[i]=b.cells[i]===us
    x[P+i]=b.cells[i]===-us
    x[2*P+i]=b.last===i
    x[3*P+i]=b.ko===i
    x[4*P+i]=us===1
    x[5*P+i]=b.passes>0
    if(b.cells[i] || b.ko===i)continue
    let empty=0, connected=false, capture=false, escape=false, eye=true
    for(const j of around[i]){
      if(b.cells[j]!==us)eye=false
      if(!b.cells[j])empty++
      else if(b.cells[j]===us){
        if(gs[j].liberties>1)connected=true
        if(gs[j].liberties===1)escape=true
      }else if(gs[j].liberties===1)capture=true
    }
    if(eye){
      let bad=0
      for(const dx of [-1,1])for(const dy of [-1,1]){
        const col=i%19+dx, row=Math.floor(i/19)+dy
        if(col>=0 && col<19 && row>=0 && row<19 && b.cells[row*19+col]===-us)bad++
      }
      eye=bad<(around[i].length===4?2:1)
    }
    x[6*P+i]=empty>0 || connected || capture
    x[7*P+i]=capture
    x[8*P+i]=escape
    x[9*P+i]=eye
    x[10*P+i]=empty>=2
  }
  return x
}

// W contains float32 parameters with the BatchNorm layers folded into convolution.
function conv(input, layer, skip){
  const [weight,bias]=layer, output=new Float32Array(bias.length*P)
  let k=0
  for(let ch=0;ch<bias.length;ch++){
    const base=ch*P
    output.fill(bias[ch],base,base+P)
    for(let plane=0;plane<input.length;plane+=P){
      for(let y=-1;y<=1;y++)for(let x=-1;x<=1;x++){
        const w=weight[k++], delta=plane-base+y*19+x
        const left=base+Math.max(0,-x), width=19-Math.abs(x)
        const last=left+P-Math.max(0,y)*19
        for(let j=left+Math.max(0,-y)*19;j<last;j+=19){
          for(let i=j;i<j+width;i++)output[i]+=w*input[i+delta]
        }
      }
    }
  }
  for(let i=0;i<output.length;i++)output[i]=Math.max(0,output[i]+(skip?skip[i]:0))
  return output
}
function linear(x,layer,relu=false){
  const [w,b]=layer, y=b.slice()
  for(let i=0;i<b.length;i++){
    let v=b[i]
    for(let j=0;j<x.length;j++)v+=x[j]*w[i*x.length+j]
    y[i]=relu?Math.max(0,v):v
  }
  return y
}
function infer(x){
  let h=conv(x,W.stem)
  for(const [layer1,layer2] of W.blocks)h=conv(conv(h,layer1),layer2,h)
  const logits=new Float32Array(P+1).fill(W.policy[1][0])
  const avg=new Float32Array(h.length/P)
  for(let c=0;c<avg.length;c++){
    let sum=0
    for(let i=0;i<P;i++){
      const a=h[c*P+i]
      sum+=a
      logits[i]+=a*W.policy[0][c]
    }
    avg[c]=sum/P
  }
  logits[P]=linear(avg,W.skip)[0]
  return [logits,Math.tanh(linear(linear(avg,W.hidden,true),W.value)[0])]
}

function expand(b){
  const x=features(b), [p,value]=infer(x)
  const finish=b.passes && score(b)*b.turn>0
  let count=0
  for(let i=0;i<P;i++){
    if(finish || !x[6*P+i] || x[9*P+i])p[i]=-Infinity
    else{
      count++
      if(b.ply<W.plies)p[i]+=(1-b.ply/W.plies)*W.opening[i]
    }
  }
  if(!b.passes && count && b.ply<400)p[P]=-Infinity
  const max=Math.max(...p)
  let total=0
  for(let i=0;i<=P;i++)total+=(p[i]=Math.exp(p[i]-max))
  for(let i=0;i<=P;i++)p[i]/=total
  return {b,p,value,n:new Uint16Array(P+1),w:new Float32Array(P+1),children:[],total:0,sum:0}
}
function simulate(node){
  let best=-Infinity, a=0
  const fpu=node.total?node.sum/node.total:node.value
  const exploration=2*Math.sqrt(1+node.total)
  for(let i=0;i<=P;i++){
    if(!node.p[i])continue
    const n=node.n[i], q=n?node.w[i]/n:fpu
    const u=q+exploration*node.p[i]/(1+n)
    if(u>best){best=u;a=i}
  }
  let v
  if(node.children[a])v=-simulate(node.children[a])
  else{
    const child=move(node.b,a)
    if(over(child))v=Math.sign(score(child))*node.b.turn
    else{
      node.children[a]=expand(child)
      v=-node.children[a].value
    }
  }
  node.n[a]++
  node.w[a]+=v
  node.total++
  node.sum+=v
  return v
}
function play({moves,sims}){
  let b=start(), visits=0, rate=0
  for(const a of moves){
    if(over(b) || !Number.isInteger(a) || a<0 || a>P || (a!==PASS && !features(b)[6*P+a]))
      throw Error('非法棋谱')
    b=move(b,a)
  }
  if(sims && !over(b)){
    const root=expand(b)
    for(let i=0;i<sims;i++)simulate(root)
    let a=0
    for(let i=1;i<=P;i++)if(root.n[i]>root.n[a] ||
      (root.n[i]===root.n[a] && root.p[i]>root.p[a]))a=i
    visits=root.n[a]
    rate=(root.w[a]/visits+1)/2
    b=move(b,a)
    moves=moves.concat(a)
  }
  const legal=over(b)?'0'.repeat(P):features(b).subarray(6*P,7*P).join('')
  return {moves,board:Array.from(b.cells,c=>c===1?'B':c===-1?'W':'.').join(''),
          score:score(b),visits,rate,over:over(b),legal,model:'latest',step:W.step}
}
self.onmessage=event=>{
  try{self.postMessage(play(event.data))}
  catch(error){self.postMessage({error:error.message})}
}
