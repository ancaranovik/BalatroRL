# Chẩn đoán cách chơi tại blind Ante 4–5

Trạng thái ngày 04/12/2026 — Script xác nhận là [`blind_lookahead_public.py`](../blind_lookahead_public.py). Lượt v1 dừng ở 7/640 ván. Lượt v2 hoàn tất 640 ván và đo được +9,86 điểm phần trăm ở Ante 5, dưới ngưỡng đi tiếp +10. V3 sửa lỗi dựng `current_round` cho Mail-In Rebate và The Idol rồi xác nhận lại một lần trên seed mới, với cùng baseline và ngân sách. Báo cáo và mã v2 được lưu trong [thư mục lượt v2](../runs/blind_lookahead_public_v2).

## Câu hỏi

Với cùng bộ bài, Joker, cấp poker hand và tài nguyên tại đầu blind, lựa chọn PlayHand và Discard bằng rollout có giúp vượt blind Ante 5 thường xuyên hơn PPO greedy không? So sánh đo dư địa cải thiện cách chơi trên những build mà baseline thực sự đưa tới các blind này.

## Panel và hai nhánh

- V3 dùng 640 seed game theo mẫu `BLINDLOOKAHEAD_PUBLIC_FIX_CONFIRM_20261204_{i:08d}` với `i` từ 0 đến 639. V2 dùng tiền tố `BLINDLOOKAHEAD_PUBLIC_CONFIRM_20261204`. Dùng tiền tố riêng cho smoke. Lưu danh sách seed và hash checkpoint, mã, phiên bản engine và cấu hình trong `protocol.json` trước khi chạy. Giữ cố định panel, kể cả khi kết quả giữa chừng vượt ngưỡng. Báo cáo hai panel riêng.
- Chơi từ Ante 1 bằng baseline đóng băng `Shop Credit + critic giữa game`. Policy lấy từ `runs/b44_shop_credit_1m/shop_credit/step_001000000.pt` và critic từ `runs/shop_swap_critic_v1/critics.pt`.
- Chụp mọi lần baseline tự nhiên bắt đầu một blind ở Ante 4 hoặc 5, tại trạng thái chọn tay đầu tiên sau `SelectBlind`. Quy tắc chọn gốc chỉ phụ thuộc diễn biến đến thời điểm đó. Giữ cả gốc baseline về sau thắng lẫn gốc baseline về sau thua. Seed không tới Ante 5 vẫn tính trong độ phủ của panel.
- Từ từng gốc chạy hai nhánh độc lập tới khi clear, thua hoặc hết giới hạn bước của blind. Đối chứng dùng PPO greedy. Ứng viên dùng cùng PPO cho các loại hành động khác và dùng rollout để chọn PlayHand hoặc Discard khi PPO greedy đề xuất một trong hai loại này. Cả hai nhận quan sát bình thường sau nước đi thực tế và được chấm trên cùng trạng thái gốc với RNG gốc. Thay đổi xảy ra bên trong blind là một phần tác động của nước đi. Kết quả nhánh rollout không thay đổi đường đi dùng để thu thập các gốc tiếp theo.

## Giới hạn rollout và cổng kiểm tra thông tin

- Cho mỗi quyết định đủ điều kiện, lấy 64 đề xuất từ PPO rồi giữ tối đa 8 hành động PlayHand/Discard khác nhau, luôn giữ nước greedy. Cho mọi ứng viên dùng chung 16 tương lai tổng hợp. Chơi phần còn lại của từng rollout bằng PPO greedy. Tối đa hóa số tương lai clear, dùng phần điểm đạt được khi chưa clear để phá hòa, sau đó ưu tiên nước greedy. Giữ cấu hình này suốt panel xác nhận.
- Bộ sinh tương lai chỉ nhận quan sát/lịch sử công khai, luật và số ngẫu nhiên độc lập với lần chơi thật. Dùng thành phần bộ bài biết được để lấy mẫu một thứ tự rút hợp lệ. Với lá úp, áp dụng các ràng buộc biết được từ game và lịch sử công khai. Nếu chưa dựng được trạng thái phù hợp hoặc trạng thái không được hỗ trợ, ứng viên dùng greedy tại quyết định đó. Ghi rõ lý do và giữ kết quả của blind trong mẫu chính. Không dùng bản snapshot thật làm đầu vào của bộ sinh.
- Trước khi dùng 640 seed, cần kiểm thử đầu-cuối trên seed kỹ thuật riêng. Với hai tình huống có cùng thông tin công khai và cùng seed của planner, thay đổi riêng seed thật, trạng thái RNG thật, thứ tự bài chưa rút hoặc danh tính các lá úp trong phạm vi hợp lệ. So danh sách ứng viên, các tương lai được dựng và hành động đã chọn. Kỳ vọng chúng giống nhau. Kiểm tra thêm PPO trên bản fork khớp kết quả PPO tự nhiên và các nước search đều hợp lệ. Mẫu kỹ thuật cần có tay lật ngửa, ca có lá úp và ca fallback.
- Kiểm tra này phát hiện lỗi cụ thể trong v1. Seed của game đi vào `tag`, sau đó đi vào seed lấy mẫu của rollout. Hàm kiểm tra hiện có truyền sẵn cùng một seed mẫu cho hai snapshot, nên chưa kiểm tra được từ đầu đến cuối. Snapshot còn lấy trực tiếp các lá trong vùng ẩn và cờ `facing` theo thứ tự thật của bộ bài. Kiểm tra quan sát không đổi sau khi dựng mẫu chưa xác nhận được mọi đầu vào của bộ sinh là công khai. Xem [script v1](../blind_lookahead.py#L82), [kiểm tra v1](../blind_lookahead.py#L227) và [giao thức minh bạch](../PAPER_TRANSPARENCY_PROTOCOL.md#L109).

V2 dựng một Jackdaw game độc lập từ `Player View`, chế độ sắp bài đã quan sát qua các hành động và một danh mục lá bài dựng từ game riêng. Bộ sinh hoán vị các lá còn lại đã biết. Nó hỗ trợ tay ngửa khi đối chiếu được bộ bài và tay úp hoàn toàn đầu The House; tay úp hỗn hợp hoặc discard có danh tính không xác định dùng greedy. Các trạng thái có Joker úp, The Pillar đang hiệu lực hoặc khác biệt trong thông tin công khai sau dựng lại cũng dùng greedy. Bộ sinh là một xấp xỉ. Các trường engine chưa quan sát được dùng mặc định tổng hợp, ví dụ rank bên dưới Stone Card, và chưa tái tạo đầy đủ phân phối điều kiện theo toàn bộ lịch sử. Báo cáo ghi độ phủ và lý do fallback để giới hạn diễn giải. Các thế giới giả lập dừng khi blind kết thúc. [Bộ dựng trạng thái](../public_blind_world.py)

## Chỉ số và quy tắc quyết định

**Chỉ số chính** là chênh lệch tỷ lệ clear **từng blind tại Ante 5** giữa hai nhánh, tính trên cùng các gốc Ante 5. Mỗi gốc có trọng số bằng nhau. Dùng bootstrap ghép cặp 10.000 lượt, lấy lại mẫu theo seed game để giữ các blind cùng ván trong một cụm. Công bố khoảng tin cậy 95%, tử số và mẫu số mỗi nhánh, số cặp cứu và hại. Tính các lần chạm giới hạn bước theo kết quả không clear và báo cáo số lần riêng.

Các chỉ số phụ gồm tỷ lệ clear blind Ante 4, tách theo Small/Big/Boss, số seed đạt từng ante, tỷ lệ quyết định có search, tỷ lệ dùng greedy do fallback, số lần đi khác greedy, thời gian và số ứng viên thực tế. Tách trường hợp chưa vượt hết Ante 5 và thắng cả game khỏi tỷ lệ clear từng blind. Ghi tiến độ theo game đã lưu, số gốc đã xử lý và thời gian còn lại. Resume chỉ dùng các game đã lưu với cùng manifest.

| Kết quả trên panel xác nhận | Quyết định |
| --- | --- |
| Ước lượng tăng ít nhất **10 điểm phần trăm** và cận dưới CI 95% trên 0 | Chuyển đúng cấu hình search đã qua ngưỡng sang một A/B dài từ Ante 1 với chính baseline đóng băng. Khóa seed mới, ngân sách và tỷ lệ thắng Boss Ante 8 làm chỉ số chính trước A/B. |
| Cận trên CI 95% dưới **+5 điểm phần trăm** | Planner và ngân sách đã thử cho thấy dư địa nhỏ trên panel. Kiểm tra độ phủ và giới hạn đề xuất của PPO trước khi chuyển trọng tâm sang build. Nếu thử học build, dùng 2–3 seed train độc lập và cùng panel đánh giá mới cho các nhánh. |
| Các trường hợp còn lại | Báo cáo chưa đủ cơ sở đi tiếp. Xem cụ thể mức bất định, fallback và số phương án search đã thực sự xét. |

Ngưỡng +10 áp dụng cho **ước lượng**. Cận dưới trên 0 hỗ trợ kết luận tăng tỷ lệ clear, còn để kết luận mức tăng ít nhất 10 điểm phần trăm một cách chắc chắn thì cận dưới cũng phải đạt +10. Nếu tỷ lệ clear tăng, cùng build tại gốc cho thấy lựa chọn nước đi có thể cứu thêm blind. Kết quả nhỏ chỉ giới hạn kết luận ở planner, panel và ngân sách đã thử. Cải thiện tỷ lệ thắng cả game và hiệu quả của distillation cần được đo riêng. Distillation chưa nằm trong lượt xác nhận này.
