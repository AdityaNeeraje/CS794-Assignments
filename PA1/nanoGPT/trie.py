class Node():
    def __init__(self):
        self.children = {}
        self.is_end_of_word = 0
        self.ks = {}
        self.vs = {}

    def compress(self):
        new_dict={}
        for child_key, child in self.children.items():
            child.compress()
            if child.is_end_of_word==0 and len(child.children)==1:
                (grandchild_key, grandchild)=list(child.children.items())[0]
                new_key = list(child_key) + list(grandchild_key)
                new_dict[tuple(new_key)]=grandchild
            else:
                new_dict[child_key]=child
        self.children = new_dict

class Trie():
    def __init__(self):
        self.root = Node()

    def insert(self, word, word_index):
        node = self.root
        for integer in word:
            if tuple([integer]) not in node.children:
                node.children[tuple([integer])] = Node()
            node = node.children[tuple([integer])]
        node.is_end_of_word = word_index        
    
    def compress(self):
        self.root.compress()