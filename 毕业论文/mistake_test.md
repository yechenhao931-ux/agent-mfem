1. 二维0.1m见方钢板，导热系数50，左200℃右0℃上下绝热；求解最大迭代次数设为3 |max_iter=3  | not_converged	 | 抬 max_iter

2. 维1m*1m，下半层k=1000上半层k=0.01，底100℃顶0℃左右绝热；不要用预条件器 | precond=none+强反差 |	病态、1000步可能不收敛 |	开 jacobi / 换 gmres	★★