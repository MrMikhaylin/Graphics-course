### Сборка

```bash
cd ~/Graphics-course
rm -rf build
mkdir build && cd build
cmake ..
cmake --build . -j
```

### Запуск

```bash
cd ~/Graphics-course
./build/tasks/deferred/deferred/deferred 
```

В 1280x720 цветовые буферы занимают 24 байта/пиксель без упаковки и 10 с упаковкой. Замер G-прохода по Vulkan timestamps на llvmpipe (120 кадров): 36,2 и 35,1 мс соответственно.