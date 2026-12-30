// 在无网络 DOM 测试环境中逐局执行回放，检查关键帧、计分和样本跳转。
const fs=require('fs'),vm=require('vm'),assert=require('assert')
const s=fs.readFileSync('任务1在线RL训练回放.html','utf8')
class Element{
 constructor(){this.children=[]}
 append(...c){this.children.push(...c)}
 replaceChildren(){this.children=[]}
 setAttribute(k,v){this[k]=v}
 scrollIntoView(){}
}
let timer=null,el={}
for(const m of s.matchAll(/ id="([^"]+)"/g))el[m[1]]=new Element()
el.data.textContent=s.split('id="data">')[1].split('</script>')[0]
const data=JSON.parse(el.data.textContent)
vm.runInNewContext(s.split('<script>')[1].split('</script>')[0],{
 setInterval:f=>{timer=f;return 1},clearInterval:()=>{timer=null},
 document:{createElement:()=>new Element(),getElementById:id=>el[id]}
})
assert.equal(el.episodes.children.length,data.cases.length)
assert.equal(el.updates.children.length,data.updates.length)
assert.equal(el.evaluations.children.length,6)
for(let i=0;i<data.cases.length;i++){
 const c=data.cases[i]
 el.episodes.children[i].onclick()
 for(const j of el.jump.children)j.onclick()
 el.slider.value=0;el.slider.oninput()
 el.play.onclick()
 for(const [idx,f] of c.frames.entries()){
   if(idx)timer()
   assert(el.view.src==='data:image/jpeg;base64,'+f.image)
   assert.equal(el.scores.children.length,16)
   assert.equal(el.scores.children.filter(x=>x.className==='win').length,1)
 }
 assert(!timer);assert.equal(el.play.textContent,'播放')
}
let count=0
for(const [j,tr] of el.updates.children.entries()){
 for(const [k,id] of data.updates[j].ids.entries()){
  tr.children[k+2].children[0].onclick()
  const w=data.windows[id]
  assert(el.status.textContent.startsWith('第 '+w.e+' 局'))
  count++
 }
}
console.log('播放、逐步评分、评测表、训练窗口跳转通过',data.cases.length,count)
