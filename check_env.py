"""打印MLP/CNN实验复现环境信息。"""
import platform,sys
import matplotlib,numpy,torch
if __name__=='__main__':
 print('Python:',sys.version.split()[0])
 print('Interpreter:',sys.executable)
 print('Platform:',platform.platform())
 print('NumPy:',numpy.__version__)
 print('Matplotlib:',matplotlib.__version__)
 print('PyTorch:',torch.__version__)
 print('CUDA available:',torch.cuda.is_available())
 print('Training device: CPU')
