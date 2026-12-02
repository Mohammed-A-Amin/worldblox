"""Partition a facade rectangle by repeated front-plane and backing-plane returns."""
import numpy as np


def partition(cells, depth, strips, front, backing):
    shape=backing.shape
    back=backing.ravel()[cells]
    front_dist=np.abs(depth-front)
    back_dist=np.abs(depth-back)
    # Each strip has at most one vote in a cell, irrespective of sampling density.
    score=np.zeros(backing.size)
    for strip in np.unique(strips):
        use=strips==strip
        near=np.bincount(cells[use&(front_dist<.18)],minlength=backing.size)
        rear=np.bincount(cells[use&(back_dist<.18)],minlength=backing.size)
        score+=(near-rear)/np.maximum(near+rear,2)
    score=score.reshape(shape)
    # Compare the savings in misclassified cell votes to the length of the new cut.
    # Stop where a split buys less than one half-vote per metre of cut edge.
    mask=np.zeros(shape,dtype=bool)
    def split(r0,r1,c0,c1):
        patch=score[r0:r1,c0:c1]
        total=patch.sum()
        best=0
        children=None
        for axis in (0,1):
            sums=patch.sum(axis=1-axis).cumsum()
            for k in range(2,len(sums)-1):
                left=sums[k-1]
                gain=(abs(left)+abs(total-left)-abs(total))/2-.25*patch.shape[1-axis]
                if gain>best:
                    best=gain
                    children=((r0,r0+k,c0,c1),(r0+k,r1,c0,c1)) if axis==0 else ((r0,r1,c0,c0+k),(r0,r1,c0+k,c1))
        if children:
            for child in children:split(*child)
        else:
            mask[r0:r1,c0:c1]=total>0
    split(0,shape[0],0,shape[1])
    return mask
