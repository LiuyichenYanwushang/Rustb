<!-- deep-ptc:project-cards v1 next=R1,F1,Q1,T12 -->
# Project cards

> Maintained by Deep PTC in DeepSeek Harness: edit in a Deep PTC conversation, view 特点卡片 / Project cards.
> User-approved settings guide this project. Features and requirements are records that can be checked and corrected.

## Completed tasks / 已完成任务
<!-- card id=tasks kind=tasks rev=11 updated=2026-12-24T09:17:19.089Z -->

- **T1** [done] 在 Rustb 中完成共面自旋群/自旋点群体系的哈密顿量强行对称化，并适配由另一路 AI 维护的 cryspglib 共 — Rustb 共面自旋群/自旋点群哈密顿量对称化已实现并通过集成测试；cryspglib 已移交另一路 AI。 (12/23)
- **T2** [done] 查看最新 cryspglib 的共面自旋群 API，并据此把 Rustb 的共面自旋群哈密顿量强行对称化流程和接口改成与 — Rustb 共面自旋群对称化已统一到磁群同款 symmetrize_hamiltonian 流程，复用 BasisSymmetryRepresentation/AtomicOrbitalBasis。 (12/23)
- **T3** [done] 对 Rustb 本次共面自旋群/自旋点群强行对称化及统一接口改动执行 git commit 并 push 到当前上游分支 — Rustb 共面自旋群对称化统一改动已提交 d24895e 并推送 orign/master。 (12/24)
- **T4** [done] 修复 Rustb 中 coplanar_spin_action_matrix 缺少平面基共轭的 bug：把 3D 旋转从 — 已修复共面自旋提升缺少平面基共轭的 bug（E·B→E·B·Eᵀ），并补负平面基回归测试。 (12/24)
- **T5** [done] 对本次修复 coplanar_spin_action_matrix 缺少 Eᵀ 共轭及新增回归测试的 Rustb 改动执 — 已提交 b28fa75：修复共面自旋提升的平面基共轭并补负平面基回归测试。 (12/24)
- **T6** [done] 把最新 cryspglib 的 CoplanarSpinSpaceGroup 接入 Rustb 强行对称化流程：允许直接 — 最新 cryspglib CoplanarSpinSpaceGroup 已接入 Rustb 强行对称化，并可从 Model 磁矩直接检测。 (12/24)
- **T7** [done] 定位并优化 Rustb 共面自旋群/共面自旋空间群强行对称化（Model::symmetrize_hamiltonian — 共面对称化引入稀疏 D†HD 收缩，实际 MnPSe3 投影提速约 10.7 倍且结果一致。 (12/24)
- **T8** [done] 把本次 Rustb 中已完成的 CoplanarSpinSpaceGroup 接入与共面对称化稀疏性能优化执行 git — 已提交 37c4c00（全部工作树改动，未 push），并只读梳理引用会话的 Wannier90/Rustb 对称化排查状态。 (12/24)
- **T9** [done] 以 MnPSe3 21.79_symm 的自旋分块修正版 Wannier90 模型为例，逐个检查 Rustb 强行对称化 — 已核查 MnPSe3 强行对称化：算法本身正确且输出对称，但输入 Wannier 模型以约 1e-2 eV 违反原子轨道表示，导致投影改变能带；未发现需修复的 Rustb bug。 (12/24)
- **T10** [done] 核查引用会话发现的问题：Rustb 对 MnPSe3 模型强行对称化后，强跃迁出现异常跨晶胞分配并产生 >10Å 远程跃 — 已修复 MnPSe3 强行对称化后异常远程跃迁与 K 点 910.8 meV 误差，根因为 make_supercell(I) 与 CenterResolvedBasis 的晶胞代表/sector 错位。 (12/24)
- **T11** [done] 对 Rustb 中修复 make_supercell(I) 晶胞规范与 CenterResolvedBasis 轨道晶胞 — 已提交 12abe68：修复超胞恒等/原子吸附与 CenterResolvedBasis 轨道晶胞代表 sector 映射。 (12/24)
