// Runs inside a dedicated worker.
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
    x[8*P+i]=escape && x[6*P+i] && (empty>=2 || groups(move(b,i))[i].liberties>=2)
    x[9*P+i]=eye
    x[10*P+i]=empty>=2
  }
  return x
}

// W contains float32 parameters with the BatchNorm layers folded into convolution.
function linear(x,layer,relu=false){
  const [w,b]=layer, y=b.slice()
  for(let i=0;i<b.length;i++){
    let v=b[i]
    for(let j=0;j<x.length;j++)v+=x[j]*w[i*x.length+j]
    y[i]=relu?Math.max(0,v):v
  }
  return y
}
function pool(h){
  const channels=h.length/P, stats=new Float32Array(2*channels)
  for(let c=0;c<channels;c++){
    let sum=0, max=-Infinity
    for(let i=0;i<P;i++){
      const v=h[c*P+i]
      sum+=v
      max=Math.max(max,v)
    }
    stats[c]=sum/P
    stats[c+channels]=max
  }
  return stats
}
function pointwise(h,[w,b]){
  const out=new Float32Array(P).fill(b[0])
  for(let c=0;c<w.length;c++)
    for(let i=0;i<P;i++)out[i]+=h[c*P+i]*w[c]
  return out
}
function infer(x,withOwner=false){
  let h=conv(x,W.stem)
  for(const [layer1,layer2,context] of W.blocks){
    const mid=conv(h,layer1)
    if(context){
      const bias=linear(pool(mid),context)
      for(let c=0;c<bias.length;c++)
        for(let i=0;i<P;i++)mid[c*P+i]+=bias[c]
    }
    h=conv(mid,layer2,h)
  }
  const stats=pool(h), avg=stats.subarray(0,stats.length/2)
  const logits=new Float32Array(P+1)
  logits.set(pointwise(h,W.policy))
  logits[P]=linear(avg,W.skip)[0]
  const win=Math.tanh(linear(linear(avg,W.hidden,true),W.value)[0])
  const margin=100*linear(linear(stats,W.score[0],true),W.score[1])[0]
  const owner=withOwner?pointwise(h,W.owner).map(Math.tanh):null
  return [logits,.95*win+.05*Math.tanh(margin/20),margin,owner]
}

function endgameAction(root,action){
  const b=root.b
  if(b.ply<400 || b.passes || b.ply>=721)return action
  let a=0
  for(let i=1;i<P;i++)if(root.n[i]>root.n[a] ||
    (root.n[i]===root.n[a] && root.p[i]>root.p[a]))a=i
  if(!root.p[a])return PASS
  const own=infer(features(b),true)[3]
  const [,,margin,next]=infer(features(move(b,a)),true)
  const gain=infer(features(move(b,PASS)))[2]-margin
  let confidence=0, drift=0
  for(let i=0;i<P;i++){
    confidence+=Math.abs(own[i])
    drift+=Math.abs(own[i]+next[i])
  }
  if(confidence/P>=.85 && drift/P<=.035 && gain<=.5)return PASS
  return action===PASS && gain>.5 && root.n[a]>0?a:action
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
function simulate(node,forced=-1){
  let best=-Infinity, a=0
  const fpu=node.total?node.sum/node.total:node.value
  const exploration=2*Math.sqrt(1+node.total)
  for(let i=0;i<=P;i++){
    if(!node.p[i])continue
    const n=node.n[i], q=n?node.w[i]/n:fpu
    const u=q+exploration*node.p[i]/(1+n)
    if(u>best){best=u;a=i}
  }
  if(forced>=0)a=forced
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
// Reproducible partial shuffle of legal board moves, independent of prior.
function globalCandidates(b,sims){
  if(b.passes && score(b)*b.turn>0)return []
  const x=features(b), legal=[]
  let seed=b.ply+1
  for(let i=0;i<P;i++){
    seed=(Math.imul(seed,31)+b.cells[i]+1)>>>0
    if(x[6*P+i])legal.push(i)
  }
  const k=Math.min(4,Math.floor(sims/4),legal.length)
  for(let i=0;i<k;i++){
    seed=(Math.imul(seed,1664525)+1013904223)>>>0
    const j=i+Math.floor((seed/4294967296)*(legal.length-i))
    const tmp=legal[i]
    legal[i]=legal[j]
    legal[j]=tmp
  }
  return legal.slice(0,k)
}
function searchRoot(b,sims){
  const root=expand(b), forced=globalCandidates(b,sims)
  for(let i=0;i<sims;i++)simulate(root,forced[i])
  return root
}
function play({moves,sims}){
  let b=start(), visits=0, rate=0
  for(const a of moves){
    if(over(b) || !Number.isInteger(a) || a<0 || a>P || (a!==PASS && !features(b)[6*P+a]))
      throw Error('非法棋谱')
    b=move(b,a)
  }
  if(sims && !over(b)){
    const root=searchRoot(b,sims)
    let a=0
    for(let i=1;i<=P;i++)if(root.n[i]>root.n[a] ||
      (root.n[i]===root.n[a] && root.p[i]>root.p[a]))a=i
    a=endgameAction(root,a)
    visits=root.n[a]
    rate=visits?(root.w[a]/visits+1)/2:.5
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
