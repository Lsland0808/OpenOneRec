"""Original entry point with resumable epoch boundaries and equivalent indexed constraints."""
from common import UP, ROOT, OUT, DEVICE, write, restore, save, clock
import os, sys, json, functools, torch, numpy as np
import train_tiger as upstream
from transformers import LogitsProcessor
from modeling.models import CorrectItemsLogitsProcessor

CK=ROOT/'checkpoints/beauty'
SMOKE='--smoke' in sys.argv

@functools.lru_cache(None)
def edges(path,n,k):
    mapping=json.load(open(path))
    ids=np.array([mapping[str(i)] for i in range(len(mapping))])
    prefix=np.zeros(len(ids),dtype=np.int64)
    tables=[]
    for col in ids.T:
        keys=prefix*k+col
        uniq, inv=np.unique(keys,return_inverse=True)
        table=np.zeros((prefix.max()+1,k),dtype=np.int32)
        table.reshape(-1)[uniq]=np.arange(1,len(uniq)+1)
        prefix=inv.reshape(-1)+1
        tables.append((torch.as_tensor(table,device=DEVICE),torch.as_tensor(prefix,device=DEVICE)))
    assert len(tables)==n
    return tables

class IndexedBeauty(LogitsProcessor):
    # Preserve upstream scatter semantics, including padded visited IDs.
    def __init__(self,num_codebooks,codebook_size,index_path,num_beams,visited_items):
        self.k=codebook_size
        self.tables=edges(index_path,num_codebooks,self.k)
        self.rows=torch.arange(len(visited_items),device=DEVICE).repeat_interleave(num_beams)
        live=torch.ones((len(visited_items),len(self.tables[0][1])),device=DEVICE,dtype=torch.int32)
        live.scatter_(1,visited_items,0)
        self.allowed=[]
        for table,idx in self.tables:
            counts=live.new_zeros((len(live),len(idx)+1))
            self.allowed.append(counts.scatter_add_(1,idx.expand_as(live),live)>0)

    def __call__(self,input_ids,scores):
        d=input_ids.size(1)-1
        node=torch.zeros_like(self.rows)
        for j in range(d):
            node=self.tables[j][0][node,(input_ids[:,j+1]-self.k*j).clamp(0,self.k-1)].long()
        legal=self.allowed[d][self.rows[:,None],self.tables[d][0][node].long()]
        if not d: legal[:,0]=True
        block=scores[:,d*self.k:(d+1)*self.k]
        block.masked_fill_(~legal,-torch.inf)
        scores[:,:d*self.k]=-torch.inf
        scores[:,(d+1)*self.k:]=-torch.inf
        return scores

class Trainer(upstream.Trainer):
    def __init__(self,**kw):
        super().__init__(**kw,checkpoint_dir=str(CK))

    def train(self):
        model,opt=self._model,self._optimizer
        step=epoch=best_epoch=0
        best=-1.
        if not SMOKE and (CK/'last.pt').exists():
            state=restore(CK/'last.pt',model,opt)
            step,epoch,best,best_epoch=[state[k] for k in ('step','epoch','best','best_epoch')]
        print('Beauty batches/epoch',len(self._train_dataloader), 'validation/test',len(self._validation_dataloader),len(self._eval_dataloader))
        start=clock()
        while step<200000 and epoch<=best_epoch+self._epochs_threshold:
            for batch in self._train_dataloader:
                model.train()
                batch={k:v.to(DEVICE) for k,v in batch.items()}
                opt.zero_grad()
                loss=model(batch).loss
                if not torch.isfinite(loss):raise ValueError('Beauty loss')
                loss.backward()
                opt.step()
                if step%50==0 or step<3:print('Beauty epoch',epoch,'step',step,'loss',loss.item(),'seconds',clock()-start)
                if SMOKE:
                    if step==5:
                        model.eval()
                        with torch.inference_mode():
                            for i,b in enumerate(self._validation_dataloader):
                                t=clock()
                                b={k:v.to(DEVICE) for k,v in b.items()}
                                pred=model(b)['predictions']
                                assert pred.shape==(len(b['user.ids']),20,4)
                                print('Beauty beam100 batch seconds',clock()-t)
                                if i==2:break
                        return
                    step+=1
                    continue
                val=self._validation_callback(step)
                test=self._eval_callback(step)
                self._metric_callback(key='loss',value=loss.item(),step_num=step,prefix='train')
                if val:
                    print('Beauty',step,'val',val,'test',test)
                    if val['ndcg@20']>=best:
                        best=float(val['ndcg@20'])
                        best_epoch=epoch
                        save(CK/'best.pt',model,opt,step=step,best=best)
                step+=1
            epoch+=1
            save(CK/'last.pt',model,opt,step=step,epoch=epoch,best=best,best_epoch=best_epoch)
        return torch.load(CK/'best.pt',map_location='cpu',weights_only=True)['model']

    def save(self):
        if not SMOKE:super().save()

    def load(self,checkpoint):
        if not SMOKE:super().load(checkpoint)

    def eval(self):
        if SMOKE:return
        metrics={k.replace('recall','hr'):float(v) for k,v in self._eval_callback(0).items()}
        ref=dict(zip(['ndcg@5','ndcg@10','ndcg@20','hr@5','hr@10','hr@20'],[.02524,.03191,.03940,.03756,.05822,.088]))
        print(metrics)
        write(OUT/'upstream_reproduction.json',dict(measured=metrics,reference=ref,delta={k:v-ref[k] for k,v in metrics.items()}))
        if metrics['ndcg@20']<=0:raise ValueError('zero Beauty NDCG')

if __name__=='__main__':
    cfg=json.loads((UP/'configs/tiger_train_config.json').read_text())
    for key in ['inter_json_path','index_json_path']:
        cfg['dataset'][key]=str((UP/cfg['dataset'][key]).resolve())
    work=ROOT/'logs/beauty_work'
    work.mkdir(parents=True,exist_ok=True)
    os.chdir(work)
    sys.argv=['train_tiger','--params','configs/tiger_train_config.json']
    upstream.parse_args=lambda:cfg
    upstream.Trainer=Trainer
    upstream.CorrectItemsLogitsProcessor=IndexedBeauty
    upstream.main()
