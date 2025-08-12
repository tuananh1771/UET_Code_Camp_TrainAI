# UET_Code_Camp_TrainAI


kiểm tra trên đthoai, bro tải ip camera về nhé
mở app ra r start sever, lấy cái IPV4 dạng: http://192.168.1.144:8080/video (cái này trên máy tôi)

tải xong tải file về, sửa lại đường dẫn sau r dán vào cmd

python d:/Train_AI/Uetcodecamp/Basket_counter.py --mode count --weights yolov8n.pt --source http://192.168.1.144:8080/video
       ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~                                            ~~~~~~~~~~~~~~~~~~~~~~~~~  
          thay đường dẫn tải file về                                                          địa chỉ lấy ở IPv4
