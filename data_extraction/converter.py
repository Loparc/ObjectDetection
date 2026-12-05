
import xml.etree.ElementTree as ET

def read_content(xml_file: str):

  tree = ET.parse(xml_file)
  root = tree.getroot()

  list_with_all_boxes = []

  filename = root.find('filename').text
  #Create the bounding boxes
  for boxes in root.iter('object'):

      ymin, xmin, ymax, xmax = None, None, None, None

      ymin = int(boxes.find("bndbox/ymin").text)
      xmin = int(boxes.find("bndbox/xmin").text)
      ymax = int(boxes.find("bndbox/ymax").text)
      xmax = int(boxes.find("bndbox/xmax").text)

      list_with_single_boxes = [xmin, ymin, xmax, ymax]
      list_with_all_boxes.append(list_with_single_boxes)

  return filename, list_with_all_boxes

if __name__ == "__main__":
  name, boxes = read_content("file.xml")
