from forest_builder import topics,arrange
from common import *
from concurrent.futures import ProcessPoolExecutor

def group(job):
    i,x=job
    return arrange(x,i,4,'semantic')[0]

if __name__=='__main__':
    ids=np.load(RUN/'aug_dp.npy')
    w=np.load(RUN/'aug_w_train.npy')
    x=topics(w,ids)
    windows=np.arange(len(ids)//16*16).reshape(-1,16)
    if len(ids)%16:windows=np.vstack((windows,np.arange(len(ids)-16,len(ids))))
    with ProcessPoolExecutor(12) as pool:
        order=np.stack(list(pool.map(group,enumerate(x[windows]),chunksize=10)))
    leaves=np.take_along_axis(windows,order,1)
    assert np.all(np.sort(leaves,1)==windows)
    np.save(RUN/'aug_order.npy',leaves)
    print(leaves.shape)
